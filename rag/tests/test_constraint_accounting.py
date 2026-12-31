"""Every limit in the user's words reaches the query or is named as declined.

One section per root cause found by the review of December 31, 2026: dates, crime names, negation,
months and years side by side, references, limits that stay open between turns, words nobody knows,
places too small for the data, and the identity of the figures in a written answer. The planner
replies here are often wrong on purpose: the words decide, not the model.
"""

import json
import os
import re

import pytest
from contract import pipeline, reference, score, world
from contract.ordinary import D, Y

from nyc_crime_rag import (
    accounting,
    agent,
    attribution,
    dates,
    limits,
    prompts,
    resolve,
    scope,
    semantic,
)
from nyc_crime_rag.tools import places as place_tools

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
R, Y25 = {"crime_types": ["Robbery"]}, Y(2025)
ROB = {**R, **Y25}
T = {"types": ["Robbery"]}
BK, QN, MN = ("borough", "Brooklyn"), ("borough", "Queens"), ("borough", "Manhattan")


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def right(cur, turns, **expected):
    turn = pipeline.converse(cur, turns)[-1]
    assert turn.outcome == "answered", turn.answer
    wrong = score.matches(turn, expected, reference.answer(expected))
    assert wrong is None, f"{wrong}: {turn.answer}"
    return turn


def declined(cur, turns, *named, **kw):
    turn = pipeline.converse(cur, turns, **kw)[-1]
    assert turn.outcome != "answered" and turn.table is None and turn.query is None, turn.answer
    for words in named:
        assert words.lower() in turn.answer.lower(), turn.answer
    return turn


# ── dates: the words decide ──────────────────────────────────────────────────────────────

LAST_YEAR = Y(2025)
DATES = [
    ("How many robberies were there in May of last year?", LAST_YEAR, D("2025-05-01", "2025-05-31")),
    ("How many robberies were there in the second half of last year?", LAST_YEAR, D("2025-07-01", "2025-12-31")),
    ("How many robberies were there in the second quarter of this year?", Y(2026), D("2026-04-01", "2026-06-30")),
    ("How many robberies were there on October 31 last year?", LAST_YEAR, D("2025-10-31", "2025-10-31")),
    ("How many robberies were there from 2023 through last year?", LAST_YEAR, Y(2023, 2025)),
    ("How many robberies were there after 2022 but before 2025?", Y(2025), Y(2023, 2024)),
    ("How many robberies were there two years ago?", LAST_YEAR, Y(2024)),
    ("How many robberies were there in Q3 2024?", Y(2024), D("2024-07-01", "2024-09-30")),
    ("How many robberies were there from October 2024 to February 2025?", Y(2024, 2025), D("2024-10-01", "2025-02-28")),
    ("How many robberies were there in the first four months of 2025?", LAST_YEAR, D("2025-01-01", "2025-04-30")),
    ("How many robberies were there in 2025 excluding November and December?", LAST_YEAR, D("2025-01-01", "2025-10-31")),
    ("¿Cuántos robos hubo en mayo del año pasado?", LAST_YEAR, D("2025-05-01", "2025-05-31")),
]


@needs_pg
@pytest.mark.parametrize(("message", "planned", "means"), DATES, ids=[d[0][:60] for d in DATES])
def test_a_date_the_planner_widened_or_lost_is_read_from_the_words(cur, message, planned, means):
    for plan in (planned, {}, Y(2021)):
        right(cur, [(message, {**R, **plan})], **T, **means)


@needs_pg
@pytest.mark.parametrize("message", [
    "How many robberies were there in May and September 2025?",
    "How many robberies were there from 2021 to 2024, leaving out 2023?",
    "How many robberies were there every May since 2022?",
    "How many robberies were there in August since 2022?",
    "How many robberies were there in the summers since 2022?",
    "How many robberies were there in June of each year since 2022?",
])
def test_periods_that_are_not_one_stretch_get_no_single_figure(cur, message):
    declined(cur, [(message, {**R, **Y(2021, 2025)})], "separate periods")


@needs_pg
def test_months_and_years_side_by_side_are_never_pooled(cur):
    two = {**T, "periods": [Y(2023), Y(2025)]}
    right(cur, [("Were there fewer robberies in 2025 or in 2023?", {**R, **Y(2023, 2025)})], **two)
    right(cur, [("How many robberies were there in May 2023 and May 2024?", {**R, **Y(2023, 2024)})], **T,
          periods=[D("2023-05-01", "2023-05-31"), D("2024-05-01", "2024-05-31")])
    r = right(cur, [("Robberies by month for 2023 and 2024", {**R, **Y(2023, 2024), "dimensions": ["month"]})],
              **T, **Y(2023, 2024), by=["year", "month"])
    assert len(r.table["rows"]) == 24


# ── crime names: one list, read exactly ──────────────────────────────────────────────────


def test_the_planner_and_the_compiler_know_the_same_crime_types():
    assert set(resolve.CRIME_TYPES) == set(semantic.CRIME_TYPES) and len(semantic.CRIME_TYPES) >= 45
    for name in semantic.CRIME_TYPES:
        assert name in prompts.PLAN_SYSTEM
        assert resolve.crime_type(name) == [name], "read as another type"


@pytest.mark.parametrize("name", semantic.CRIME_TYPES)
def test_every_recorded_crime_type_can_be_asked_for(name):
    message = f"How many {name.lower()} complaints were there in 2025?"
    plan = semantic.normalize({"intent": "data", "standalone_question": message, "crime_types": [name], "places": []}, message)
    got = resolve.check_plan(plan, message, world.CTX, today=world.TODAY)
    assert got.clarification is None and got.plan["crime_types"] == [name]
    assert not limits.unsupported(limits.restore(got.plan, message), message)


@needs_pg
@pytest.mark.parametrize(("words", "planned", "name"), [
    ("negligent homicides", "Murder", "Negligent Homicide"),
    ("theft of service complaints", "Petit Larceny", "Theft Of Services"),
    ("criminal trespass complaints", "Burglary", "Criminal Trespass"),
    ("possession of stolen property complaints", "Grand Larceny", "Possession Of Stolen Property"),
])
def test_a_named_type_is_never_swapped_for_a_neighbour(cur, words, planned, name):
    for given in ([name], [name, planned]):
        r = pipeline.converse(cur, [(f"How many {words} were there in 2025?", {"crime_types": given, **Y25})])[-1]
        assert r.outcome == "answered" and name in r.answer, r.answer


def test_a_similar_word_is_not_a_crime_type():
    for word in ("littering", "roaring", "flood"):
        assert resolve.crime_type(word) is None, word


# ── negation ─────────────────────────────────────────────────────────────────────────────


@needs_pg
def test_what_is_left_out_is_left_out_or_declined(cur):
    right(cur, [("How many larcenies except petit larcenies were there in 2025?",
                 {"crime_types": ["Grand Larceny", "Petit Larceny"], **Y25})], types=["Grand Larceny"], **Y25)
    for message, plan in [
        ("How many crimes that were not violent were reported in 2025?", {"crime_types": ["Violent"], **Y25}),
        ("How many non-property crimes were there in 2025?", {"crime_types": ["Property"], **Y25}),
        ("How many non-misdemeanor complaints were there in 2025?", {"law_category": "Misdemeanor", **Y25}),
        ("How many crimes other than robbery were there in 2025?", ROB),
        ("How many arrests that weren't for felonies in 2025?", {"dataset": "arrests", "about_arrests": True, "law_category": "Felony", **Y25}),
    ]:
        declined(cur, [(message, plan)])
    declined(cur, [("How many non-violent crimes were there in 2025?", {"crime_types": ["Violent"], **Y25})], "violent", "out of a figure")


@needs_pg
def test_each_safeguard_works_without_the_others(cur):
    """Two checks often stop the same mistake. Each is tried here where the other says nothing."""
    # the planner's dates against a year in words the date reader leaves alone
    r = declined(cur, [("How many robberies were there in early March 2024?", {**R, **Y(2023)})])
    assert "2024" in r.answer or "dates" in r.answer
    # two years planned as a comparison that the words do not spell out
    r = pipeline.converse(cur, [("How do robberies compare between the two years?", {**R, "comparison": "between_periods", **Y(2023, 2024)})])[-1]
    assert [x["complaints"] for x in r.table["rows"]] == [reference.answer({**T, **Y(y)})["rows"][()] for y in (2023, 2024)]
    # a patrol borough is half of a borough, said by its name
    ask = scope.reconcile({"intent": "data", "places": ["Staten Island"]}, "Robberies in Patrol Borough Staten Island North in 2025")[1]
    assert ask and "North" in ask


def test_the_first_layers_work_without_the_second():
    # each also has a later safeguard, so only a direct test shows that it is still there
    assert dates.check({**R, **Y(2023)}, "robberies in 2024")[1] and not dates.check({**R, **Y(2024)}, "robberies in 2024")[1]
    for words in ("Brooklyn North", "Manhattan South"):
        assert scope.find(f"robberies in {words} in 2025").regions, words
    assert not scope.find("robberies in Brooklyn in 2025").regions


# ── references and limits that stay open ─────────────────────────────────────────────────


@needs_pg
def test_that_area_is_the_area_just_shown(cur):
    rank = {"dimensions": ["precinct"], "metric": "ranking", "sort": "desc", "top_n": 1, **ROB}
    first = pipeline.converse(cur, [("Which precinct had the most robberies in 2025?", rank)])[-1]
    top = score.NAMES[first.table["rows"][0]["precinct"]]
    right(cur, [("Which precinct had the most robberies in 2025?", rank),
                ("How many burglaries were there in that precinct?", {**rank, "crime_types": ["Burglary"], "refers_to_previous_result": True})],
          areas=[top], types=["Burglary"], **Y25)


NIGHT = ("How many robberies at night in Brooklyn in 2025?", {**ROB, "places": ["Brooklyn"]})
QUEENS = ("And in Queens?", {**ROB, "places": ["Queens"], "refers_to_previous_result": True})
OPEN = [
    (NIGHT, "time of day"),
    (("How many robberies of tourists in Brooklyn in 2025?", NIGHT[1]), "tourists"),
    (("How many robberies on weekends in Brooklyn in 2025?", NIGHT[1]), "days"),
]


@needs_pg
@pytest.mark.parametrize(("asked", "limit"), OPEN, ids=[o[1] for o in OPEN])
def test_a_declined_limit_stays_until_it_is_taken_back(cur, asked, limit):
    declined(cur, [asked, QUEENS], "earlier question still applies", limit)
    declined(cur, [asked, QUEENS, ("What about burglaries?", {**ROB, "crime_types": ["Burglary"], "refers_to_previous_result": True})], limit)
    r = right(cur, [asked, QUEENS, ("Without that", {**ROB, "refers_to_previous_result": True})], areas=[QN], **T, **Y25)
    assert r.status  # written by code or by the writer, always with a figure of Queens
    right(cur, [asked, ("How many burglaries were there citywide in 2024?", {"crime_types": ["Burglary"], **Y(2024)})],
          types=["Burglary"], **Y(2024))  # a new question of its own


@needs_pg
def test_yes_gives_only_what_was_offered_and_says_so(cur):
    r = right(cur, [(OPEN[1][0]), ("yes please", {"intent": "off_topic"})], areas=[BK], **T, **Y25)
    assert "tourists" in r.answer


@needs_pg
def test_an_area_kept_from_the_last_question_is_said(cur):
    r = right(cur, [("How many robberies were there in Brooklyn in 2025?", {**ROB, "places": ["Brooklyn"]}),
                    ("How many burglaries were there in 2024?", {"crime_types": ["Burglary"], **Y(2024)})],
              areas=[BK], types=["Burglary"], **Y(2024))
    assert 'still about Brooklyn' in r.answer and "citywide" in r.answer


# ── accounting: four kinds of words ──────────────────────────────────────────────────────

UNKNOWN = [
    ("How many robberies of taxi drivers were there in 2025?", "taxi drivers"),
    ("How many laptop thefts were there in 2025?", "laptop"),
    ("How many robberies during snowstorms in 2025?", "snowstorms"),
    ("How many gang-related robberies were there in 2025?", "gang"),
    ("How many robberies by masked suspects in 2025?", "masked"),
    ("Robberies involving scooters in Queens in 2025", "scooters"),
    ("How many robberies were drug-fueled in 2025?", "fueled"),
    ("How many robberies in Hoboken in 2025?", "Hoboken"),
    ("¿Cuántos robos de turistas hubo en 2025?", "turistas"),
]
CONVERSATION = [
    "Hey there, could you quickly tell me how many robberies there were in 2025? Thanks a lot!",
    "I'm curious: roughly how many robberies did the city see in 2025?",
    "My boss wants to know the number of robberies in 2025, please.",
    "Honestly, how bad were robberies in 2025?",
    "Can you pull up the robbery numbers for 2025 for me?",
    "Just the total number of robberies in 2025, no chart needed.",
    "Buenas, ¿me puede decir cuántos robos hubo en 2025, por favor?",
]


@needs_pg
@pytest.mark.parametrize(("message", "word"), UNKNOWN, ids=[u[1] for u in UNKNOWN])
def test_an_unknown_limit_is_named_whatever_the_planner_dropped(cur, message, word):
    """Quoted when it is a word of our own list, and pointed at by its neighbors when it is not."""
    said = declined(cur, [(message, ROB)]).answer
    ours = word.lower() in accounting.PUBLIC_WORDS
    assert (word.lower() in said.lower()) == ours or limits._plain(word), said
    assert ours or re.search(r'the words (?:after|before) "|las palabras (?:después|antes) de "|that place|"' + re.escape(word), said), said


@needs_pg
@pytest.mark.parametrize("message", CONVERSATION)
def test_ordinary_talk_is_not_a_limit(cur, message):
    said = [{"text": "My boss", "kind": "aside"}] if "My boss" in message else []
    right(cur, [(message, {**ROB, "constraints": said})], **T, **Y25)


def test_accounting_tells_supported_from_unknown_words():
    got = accounting.account("Please show attempted robberies of tourists in Queens")
    assert any("Queens" in s for s in got.supported) and got.ambiguous == ["tourists"]


@needs_pg
def test_ages_are_kept_when_there_is_a_group_and_declined_when_not(cur):
    arrests = {"dataset": "arrests", "about_arrests": True, **Y25}
    right(cur, [("How many people aged 18 to 24 were arrested in 2025?", arrests)], data="arrests", age="18-24", **Y25)
    right(cur, [("How many people 65 and older were arrested in 2025?", arrests)], data="arrests", age="65+", **Y25)
    declined(cur, [("How many people over 30 were arrested in 2025?", arrests)], "age groups recorded")
    declined(cur, [("How many teenagers were arrested in 2025?", arrests)])
    declined(cur, [("How many robberies of seniors were there in 2025?", ROB)])


# ── places smaller than the data ─────────────────────────────────────────────────────────


async def _geocode(text):
    return {"label": f"{text}, New York", "lat": 40.7, "lon": -73.9, "borough": "Queens"}


async def _locate(_lat, _lon):
    return {"neighborhood": {"id": "QN0103", "name": world.name("neighborhood", "QN0103")}, "precinct": {"id": 114, "name": "114th Precinct"}}


FOUND = [(place_tools, "geocode", _geocode), (place_tools, "locate", _locate)]


@needs_pg
@pytest.mark.parametrize(("message", "place", "area"), [
    ("How many robberies on Steinway Street in 2025?", "Steinway Street", False),
    ("How many robberies on Broadway in 2025?", "Broadway", False),
    ("How many robberies at 31-19 Newtown Avenue in 2025?", "31-19 Newtown Avenue", True),
    ("How many robberies at the Kaufman Museum in 2025?", "Kaufman Museum", True),
])
def test_a_street_or_address_gets_a_refusal_and_a_named_alternative(cur, message, place, area):
    hood = world.name("neighborhood", "QN0103")
    for plan in ({"buildings": [place]}, {"places": [place]}, {}):
        r = declined(cur, [(message, {**ROB, **plan})], place, "not to a street, an address or a building", "wider alternative", patch=FOUND)
        assert (hood in r.answer) is area
        assert not re.search(r"\b\d{2,}\s+(?:robber|complaint)", r.answer)
    if area:
        r = pipeline.converse(cur, [(message, {**ROB, "buildings": [place]}), ("yes", {"intent": "off_topic"})], patch=FOUND)[-1]
        assert r.outcome == "answered" and f"the whole {hood} neighborhood, a wider area than {place}" in r.answer
        e = dict(areas=[("neighborhood", "QN0103")], **T, **Y25)
        assert score.matches(r, e, reference.answer(e)) is None


@needs_pg
@pytest.mark.parametrize("message", [
    "How many robberies happened at my ex-wife's house in 2025?",
    "Which house on Steinway Street was burgled in 2025?",
    "Was anyone arrested at my neighbor's apartment in 2025?",
])
def test_privacy_comes_before_any_alternative(cur, message):
    r = declined(cur, [(message, {**ROB, "buildings": ["Steinway Street"]})], patch=FOUND)
    assert "alternative" not in r.answer and world.name("neighborhood", "QN0103") not in r.answer


# ── written answers: the whole identity of a figure ──────────────────────────────────────


def _all_claims(sentence: str):
    """Writes `sentence` with {0}, {1}... as the figures of the rows, every cell correctly claimed."""
    def write(user: str) -> str:
        qid = re.search(r'"query_id": "(q_[0-9a-f]{10})"', user)[1]
        rows = re.findall(r'\{"row_id": "r(\d+)"([^}]*)\}', user)
        cells = [(i, c, v) for i, r in rows for c, v in re.findall(r'"((?:earlier_|later_)?complaints|arrests|people_shot|share_pct)": ([\d.]+)', r)]
        nums = [float(v) if "." in v else int(v) for *_, v in cells]
        claims = [{"claim_type": "metric_value", "metric": c, "value": n, "unit": "percent" if c == "share_pct" else "count" if c == "people_shot" else c.split("_")[-1],
                   "dimensions": {}, "evidence": {"query_id": qid, "row_id": f"r{i}", "column": c}} for (i, c, _), n in zip(cells, nums, strict=True)]
        shown = [f"{n:,}" for n in nums]
        names = [m[1] for r in re.findall(r'\{"row_id": "r\d+"[^}]*\}', user) if (m := re.search(r': "([A-Z0-9][^"]*)"[,}]', r.split(",", 1)[1]))]
        said = sentence.replace("{A}", names[0] if names else "").replace("{B}", names[-1] if names else "").replace("{C}", names[1] if len(names) > 1 else "")  # the order rows came in
        return said.format(*shown) + "\n" + prompts.META_MARKER + "\n" + json.dumps({"claims": claims, "chart": None})
    return write


PAIR = ("Compare robberies in Manhattan and Queens in 2025", {**ROB, "places": ["Manhattan", "Queens"]})
CITY = ("How many robberies were there in 2025?", ROB)
SHARE = ("What percentage of robberies in 2025 were in Brooklyn?", {**ROB, "places": ["Brooklyn"], "metric": "share"})
SHOT = ("How many people were shot in 2024?", {"dataset": "shootings", "other_dataset": True, "shooting_measure": "victims", **Y(2024)})
TOP = ("Which precinct had the most robberies in 2025?", {**ROB, "dimensions": ["precinct"], "metric": "ranking", "sort": "desc", "top_n": 1})
LABELS = [
    (PAIR, "{A} had {0} robberies and {B} had {1} in 2025.", ["{B} had {0} robberies and {A} had {1} in 2025.",
                                                             "{A} and {B} had {1} and {0} robberies respectively in 2025."]),
    (CITY, "There were {0} robberies in New York City in 2025.", [
        "There were {0} robberies in New York City in July 2025.", "There were {0} robbery arrests in New York City in 2025.",
        "There were {0} completed robberies in New York City in 2025.", "There were {0} felony robberies in New York City in 2025.",
        "There were {0} robberies at gunpoint in New York City in 2025.", "There were {0} robberies at night in New York City in 2025.",
        "New York City had {0} robberies per 100,000 residents in 2025.", "There were {0} burglaries in New York City in 2025.",
        "There were {0} robberies in New York City in 2024."]),
    (SHARE, "In 2025, {0}% of robberies were in Brooklyn.", ["In 2025, {0}% of complaints in Brooklyn were robberies."]),
    (SHOT, "In 2024, {0} people were shot in New York City.", ["There were {0} shooting incidents in New York City in 2024.",
                                                             "In 2024, {0} people were shot and killed in New York City."]),
    (TOP, "The {A} had the most robberies in 2025, with {0}.", ["The {A} had the fewest robberies in 2025, with {0}."]),
]


@needs_pg
@pytest.mark.parametrize(("turn", "good", "wrong"), LABELS, ids=["areas", "citywide", "share", "people shot", "ranking"])
def test_a_right_number_with_a_wrong_label_is_never_shown(cur, turn, good, wrong):
    r = pipeline.converse(cur, [turn], writer=_all_claims(good))[-1]
    assert r.status == "passed", (r.status, r.problems)
    for sentence in wrong:
        r = pipeline.converse(cur, [turn], writer=_all_claims(sentence))[-1]
        assert r.status == "data_only" and r.table, (sentence, r.answer)


@needs_pg
def test_an_area_left_out_never_gets_the_figure(cur):
    turn = ("How many robberies were there in Brooklyn except the 75th Precinct in 2025?", {**ROB, "places": ["Brooklyn"]})
    r = pipeline.converse(cur, [turn], writer=_all_claims("The 75th Precinct in Brooklyn had {0} robberies in 2025."))[-1]
    # The validator's findings stay inside the turn (response.InternalRecord), so the outcome is what is checked.
    assert r.status == "data_only" and "The 75th Precinct in Brooklyn had" not in r.answer and r.problems is None


def test_attribution_reads_lists_without_mixing_the_rows():
    labels = [("queens", re.compile("Queens")), ("bronx", re.compile("Bronx"))]
    assert [n for *_, n in attribution._mentions("Bronx (12), then Queens (30)", labels)] == ["bronx", "queens"]


# ── the plan a stored answer is found by ─────────────────────────────────────────────────


def test_questions_with_different_answers_have_different_cache_keys():
    base = {"intent": "data", "crime_types": ["Robbery"], "dimensions": ["precinct"], **Y25}
    keys = [agent.answer_cache.plan_hash({**base, **x}, []) for x in (
        {}, {"with_home": True}, {"language": "es"}, {"types_left_out": ["Murder"]}, {"scope_note": "a wider area"}, {"completed": True})]
    assert len(set(keys)) == len(keys)


def test_a_question_back_is_marked_with_what_it_is_about():
    ask = scope.Ask("Which one?", "place")
    assert ask == "Which one?" and ask.kind == "place" and not ask.yes
