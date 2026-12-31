"""The forms a real planner filled in during the live check of December 31, 2026, replayed offline.

`contract/live_forms.json` holds all 38 as they came back (only the free-text reason is left out).
Four of them got no figure although the question was supported: a breakdown nobody asked for, an
exclusion written out as a list, and the wrong records. The rest of the file holds the rules that
came from them, each with the case where the rule must not apply.
"""

import datetime as dt
import json
import os
from pathlib import Path

import pytest
from contract import pipeline, reference, score, world

from nyc_crime_rag import scope, semantic

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
FORMS = json.loads((Path(__file__).parent / "contract" / "live_forms.json").read_text())
B, P, C, N = "borough", "precinct", "council_district", "neighborhood"
BK, MN, QN, BX, SI = ((B, x) for x in ("Brooklyn", "Manhattan", "Queens", "Bronx", "Staten Island"))
HOME = next(c for c, n in world.HOODS.items() if "Bay Ridge" in n)


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def Y(a, z=None):
    return {"time_start": f"{a}-01-01", "time_end": f"{z or a}-12-31"}


def one(type_=None, year=2024, **more):
    return {**({"types": [type_]} if type_ else {}), **Y(year), **more}


def change(type_, a, z, **more):
    return {"types": [type_], "periods": [Y(a), Y(z)], **more}


ROB, BUR, FEL, GL, MUR = "Robbery", "Burglary", "Felony Assault", "Grand Larceny", "Murder"
NONE = None  # no figure may be given
WANT = {
    "A01": [one(ROB, areas=[(C, 8)])], "A02": [one(BUR, 2023, areas=[(C, 34)])], "A03": [one(GL, areas=[(C, 50)], by=[P])],
    "A04": [one(ROB, areas=[BX, (C, 8)], mode="within")], "A05": [one(FEL, areas=[QN, (C, 34)], mode="within")],
    "A06": [one(ROB, areas=[(P, n) for n in (60, 61, 62, 63)])], "A07": [one(FEL, areas=[(P, 73), (P, 75)], by=[P])],
    "A08": [one(ROB, areas=[QN, BX])], "A09": [one(MUR, cuts=[BK], areas=[MN, BX, QN, SI])],
    "A10": [one(data="arrests", sex="Female", areas=[QN])], "A11": [one(ROB, 2023, completed=False, areas=[MN])],
    "A12": [one(law="Felony", areas=[SI])], "A13": [one(GL, subway=True)], "A14": [one(ROB, measure="share", part={"subway": True})],
    "A15": ["station"], "A16": [change(ROB, 2023, 2024, by=[P], top=5)], "A17": [one(BUR, by=[P], top=1, low=True)],
    "A18": [one(ROB, measure="rate", areas=[BX])], "A19": [one(ROB, neighbors_of=(P, 75))],
    "A20": [NONE],  # the made-up border map has no entry for the 44th Precinct
    "A21": [one(BUR, 2023, areas=[(N, HOME)]), one(BUR, areas=[(N, HOME)])],
    "A22": [one(data="shootings", by=[B], top=3), "second"], "A23": [one(ROB, areas=[BK], by=["month"])],
    "A24": [{"types": [ROB], "time_start": "2026-01-01", "time_end": "2026-11-27", "areas": [QN]}],
    "A25": [NONE], "A26": [NONE], "A27": [NONE], "A28": [NONE],
    "B01": [one(ROB, areas=[QN, BX])], "B02": [one(BUR, 2023, by=[B], top=1)], "B03": [change(MUR, 2022, 2023)],
    "B04": [one(areas=[BK], by=["crime_type"], top=3)], "B05": [one(ROB, by=[P], top=2)],
    "B06": [{"types": [FEL], **Y(2023, 2024), "areas": [MN], "by": ["year"]}], "B08": [one(ROB, areas=[QN, BX])],
    "B14": [one(BUR, areas=[QN])],
}


def right(turn, e) -> str | None:
    return score.matches(turn, e, reference.answer(e)) if turn.outcome == "answered" else f"no answer: {turn.answer[:160]}"


def ask(cur, *turns):
    return pipeline.converse(cur, [(q, f or {}) for q, f in turns])


def test_every_form_of_the_live_check_is_here():
    assert sum(f is not None for _, ts in FORMS for _, f in ts) == 38
    assert {i for i, _ in FORMS} == set(WANT)


@needs_pg
@pytest.mark.parametrize("case", FORMS, ids=lambda c: c[0])
def test_live_form(cur, case):
    id_, turns = case
    for t, e in zip(ask(cur, *turns), WANT[id_], strict=True):
        if e is NONE:
            assert t.outcome != "answered" and t.table is None and t.query is None
        elif e == "station":
            assert t.outcome == "answered" and t.table["columns"][-1] == "per_million_riders"
        elif e == "second":  # the second borough of the list on the page, whatever the planner named
            n = reference.answer(one(ROB, areas=[QN]))["rows"][()]
            assert t.outcome == "answered" and str(n) in t.answer and "Queens" in t.answer
        else:
            assert right(t, e) is None
            assert not repeated(t.answer), t.answer


def repeated(answer: str) -> list[str]:
    """Names said twice in a row: "Queens, Queens", "the Bronx, the Bronx"."""
    names = ["Queens", "the Bronx", "Bronx", "Brooklyn", "Manhattan", "Staten Island"]
    return [n for n in names if f"{n.lower()}, {n.lower()}" in answer.lower()]


SENTENCES = {  # the whole first line, with the figure left open
    "A04": "There were {} reported robberies in the Bronx part of Council District 8 in 2024.",
    "A05": "There were {} reported felony assaults in the Queens part of Council District 34 in 2024.",
    "A07": "There were {} reported felony assaults in the 73rd Precinct and the 75th Precinct in 2024 in all.",
    "A10": "There were {} arrests (women and girls only) in Queens in 2024.",
    "A12": "There were {} reported felonies on Staten Island in 2024.",
    "B06": "Reported felony assaults in Manhattan rose from {} in 2023 to {} in 2024.",
    "B08": "The Bronx had fewer reported robberies than Queens in 2024: {} against {}.",
}


@needs_pg
@pytest.mark.parametrize("id_", SENTENCES)
def test_the_sentence_reads_as_one(cur, id_):
    import re
    t = ask(cur, *dict(FORMS)[id_])[0]
    want = re.escape(SENTENCES[id_]).replace(r"\{\}", r"[\d,]+")
    assert re.fullmatch(want, t.answer.split("\n")[0]), t.answer


@needs_pg
def test_what_a_row_or_a_part_year_covers_is_said(cur):
    parts = ask(cur, *dict(FORMS)["A03"])[0].answer
    assert "Each row counts only the part inside Council District 50." in parts and parts.count("Council District 50") == 2
    both = ask(cur, ("Robberies in Queens and the Bronx in 2024 by borough", {"places": ["Queens", "Bronx"], "crime_types": [ROB], "dimensions": [B], **Y(2024)}))[0]
    assert right(both, one(ROB, areas=[QN, BX])) is None and not repeated(both.answer)
    part = ask(cur, ("Compare burglaries in Brooklyn in 2025 and 2026",
                     {"places": ["Brooklyn"], "crime_types": [BUR], "dimensions": ["year"], **Y(2025, 2026)}))[0].answer
    assert " rose " not in part and " fell " not in part and "year-to-date" in part  # eleven months against twelve


# ── a breakdown that can hold one value ──────────────────────────────────────────────────

BASE = {"intent": "data", "dataset": "complaints", "metric": "count", "crime_types": [ROB], "area_mode": "each", "time_grain": "none"}
Y24 = (dt.date(2024, 1, 1), dt.date(2024, 12, 31))


def at(kind, v, **more):
    return {"primary": {"area_type": kind, "id": v, "name": str(v)}, **more}


def kept(dims, places=(), message="How many robberies were there?", when=Y24, had=(), **plan):
    return semantic.drop_single_values({**BASE, **plan, "dimensions": list(dims)}, list(places), message, *when, had=had)["dimensions"]


@pytest.mark.parametrize("dims,places,plan,left", [
    (["borough", "crime_type", "year"], [at(B, "Bronx")], {}, []),
    (["borough", "council_district", "crime_type"], [at(B, "Queens"), at(C, 34)], {"area_mode": "within"}, []),
    (["borough", "sex"], [at(B, "Queens")], {"sex": "Female", "dataset": "arrests"}, []),
    (["borough", "month"], [at(B, "Queens")], {}, ["month"]),
    (["borough", "precinct"], [at(P, 75)], {}, []),  # a precinct lies in one borough
    (["crime_category"], [], {"crime_types": ["Violent"]}, []),
    (["borough", "month"], [at(B, "Queens"), at(B, "Bronx")], {}, ["month"]),  # each has a block of its own
    (["precinct", "year"], [at(P, 14), at(P, 75)], {}, ["precinct"]),
])
def test_a_breakdown_with_one_value_goes(dims, places, plan, left):
    assert kept(dims, places, **plan) == left


@pytest.mark.parametrize("dims,places,plan", [
    (["borough"], [], {}),  # every borough
    (["precinct"], [at(B, "Bronx")], {}),  # the precincts of one borough
    (["borough"], [at(C, 34)], {}),  # a district across a borough line has two
    (["crime_type"], [], {"crime_types": [ROB, BUR]}),
    (["crime_type"], [], {"crime_types": []}),
    (["crime_type"], [], {"crime_types": ["Violent"]}),  # a category holds several types
    (["borough"], [at(B, "Queens"), at(B, "Bronx")], {"area_mode": "together"}),
    (["borough"], [at(B, "Brooklyn", cut=True)], {}),  # the other four
    (["sex", "age_group"], [], {"dataset": "arrests"}),
    (["law_category"], [], {}),
    (["hour"], [at(B, "Bronx")], {}),
    (["precinct"], [at(P, 75)], {"requires_graph_relationships": True}),  # its neighbors
    (["month"], [], {"average_per": "month"}),
    (["borough"], [{"primary": None}], {}),
])
def test_a_real_breakdown_stays(dims, places, plan):
    assert kept(dims, places, **plan) == dims


def test_periods_decide_whether_a_year_or_month_is_one_value():
    two = (dt.date(2023, 1, 1), dt.date(2024, 12, 31))
    march = (dt.date(2024, 3, 1), dt.date(2024, 3, 31))
    assert kept(["year"]) == [] and kept(["year"], when=two) == ["year"]
    assert kept(["month"]) == ["month"] and kept(["month"], when=march) == []
    assert kept(["year"], comparison="previous_year") == ["year"]


@pytest.mark.parametrize("dim,message", [
    ("borough", "Robberies in the Bronx by borough"), ("borough", "Which borough had the most robberies, the Bronx?"),
    ("year", "Robberies in the Bronx in 2024, by year"), ("crime_type", "Show robberies in the Bronx by crime type"),
])
def test_a_breakdown_in_the_words_stays(dim, message):
    assert kept([dim], [at(B, "Bronx")], message) == [dim]


def test_a_breakdown_from_before_and_a_ranking_stay():
    assert kept(["precinct"], [at(P, 75)], "And the 75th?", had=("precinct",)) == ["precinct"]
    assert kept(["borough"], [at(B, "Bronx")], metric="ranking", top_n=1) == ["borough"]


@pytest.mark.parametrize("limits", [{}, {"sex": "Female", "age_group": "18-24", "law_category": "Felony", "completed": False,
                                         "subway_premises": True, "time_start": "2024-01-01", "time_end": "2024-12-31"}])
def test_nothing_but_the_breakdown_changes(limits):
    plan = {**BASE, **limits, "dimensions": ["borough", "crime_type", "year", "month"], "places": ["Bronx"], "cut_places": ["75th Precinct"]}
    out = semantic.drop_single_values(plan, [at(B, "Bronx"), at(P, 75, cut=True)], "How many?", *Y24)
    assert out["dimensions"] == ["month"]
    assert {k: v for k, v in out.items() if k not in ("dimensions", "time_grain", "sort")} == \
        {k: v for k, v in plan.items() if k not in ("dimensions", "time_grain", "sort")}


# ── areas left out ───────────────────────────────────────────────────────────────────────

FOUR = ["Manhattan", "Queens", "Bronx", "Staten Island"]


def form(places=(), type_=ROB, year=2024, dims=(), **more):
    return {"places": list(places), "crime_types": [type_] if type_ else [], "dimensions": list(dims), **Y(year), **more}


CUTS = [
    ("How many robberies in 2024 in every borough except Brooklyn?", form(FOUR, dims=[B]), one(ROB, areas=[MN, BX, QN, SI])),
    ("How many robberies in 2024 in every borough except Brooklyn?", form(FOUR[:2], dims=[B]), one(ROB, areas=[MN, BX, QN, SI])),
    ("Robberies outside Manhattan and Brooklyn in 2024?", form(["Queens", "Bronx", "Staten Island"]), one(ROB, cuts=[MN, BK])),
    ("Combined, how many robberies did all boroughs except the Bronx and Queens have in 2024?",
     form(["Manhattan", "Brooklyn", "Staten Island"], dims=[B, "month"]), one(ROB, areas=[MN, BK, SI], mode="together", by=["month"])),
    ("How many robberies in Brooklyn excluding the 75th Precinct in 2024?", form([f"{n}th Precinct" for n in (60, 66, 67, 68, 69, 70, 76, 77)]),
     one(ROB, areas=[BK], cuts=[(P, 75)])),
    ("Which borough other than Queens had the most robberies in 2024?", form(["Manhattan", "Brooklyn", "Bronx", "Staten Island"], dims=[B], top_n=1, sort="desc"),
     one(ROB, areas=[MN, BX, BK, SI], top=1)),
    ("Robberies in Queens, the Bronx and Manhattan, not Brooklyn, in 2024", form(["Queens", "Bronx", "Manhattan"]), one(ROB, areas=[QN, BX, MN])),
    ("Robberies in Queens, the Bronx and Manhattan, excluding Brooklyn, in 2024", form(["Queens", "Bronx", "Manhattan"]), one(ROB, areas=[QN, BX, MN])),
    ("How many robberies were there everywhere except Queens in 2024?", form(["Manhattan", "Brooklyn", "Bronx", "Staten Island"]), one(ROB, cuts=[QN])),
    ("How many robberies were in the Queens side of Council District 34 in 2024?", form(["Queens", "Council District 34"], dims=[B, C]),
     one(ROB, areas=[QN, (C, 34)], mode="within")),
    ("What share of 2024 robberies outside Manhattan were in the subway?", form(["Brooklyn", "Queens", "Bronx", "Staten Island"], metric="share", dataset="subway"),
     one(ROB, cuts=[MN], measure="share", part={"subway": True})),
]


@needs_pg
@pytest.mark.parametrize("message,plan,e", CUTS, ids=lambda x: x if isinstance(x, str) else "")
def test_areas_left_out(cur, message, plan, e):
    assert right(ask(cur, (message, plan))[0], e) is None


@needs_pg
def test_a_rate_or_share_without_one_borough_is_that_of_the_others(cur):
    others = [BX, BK, QN, SI]
    n = sum(reference.answer(one(ROB, areas=[a]))["rows"][()] for a in others)
    people = sum(reference._population(a) for a in others)
    t = ask(cur, ("What was the robbery rate per 100,000 residents outside Manhattan in 2024?",
                  form(["Brooklyn", "Queens", "Bronx", "Staten Island"], metric="rate_per_100k", dims=["crime_type"])))[0]
    assert t.table["rows"] == [{"complaints": n, "population": people, "per_100k_residents": round(100000 * n / people, 1)}]
    t = ask(cur, ("What share of 2024 robberies were in boroughs other than Manhattan?",
                  form(["Brooklyn", "Queens", "Bronx", "Staten Island"], metric="share", dims=[B])))[0]
    city = reference.answer(one(ROB))["rows"][()]
    assert t.table["rows"] == [{"matching": n, "all_complaints": city, "share_pct": round(100 * n / city, 1)}]


@needs_pg
def test_leaving_one_borough_out_is_the_same_as_naming_the_others(cur):
    def rows(message, plan):
        t = ask(cur, (message, plan))[0]
        return {next(r[c] for c in ("area", "borough") if c in r): r["complaints"] for r in t.table["rows"]}
    out = rows("How many robberies in 2024 in each borough except Brooklyn?", form(FOUR, dims=[B]))
    named = rows("How many robberies in 2024 in Manhattan, Queens, the Bronx and Staten Island?", form(FOUR, dims=[B]))
    assert out == named and len(out) == 4 and "Brooklyn" not in out


@needs_pg
@pytest.mark.parametrize("message,places,says", [
    ("How many robberies in Queens and Brooklyn, except Brooklyn, in 2024?", ["Queens"], "leaves it out"),
    ("How many robberies in Brooklyn, excluding Brooklyn, in 2024?", [], "leaves it out"),
    ("How many robberies in 2024 excluding Manhattan, the Bronx, Brooklyn, Queens and Staten Island?", [], "all five"),
    ("How many robberies in Queens excluding the 75th Precinct in 2024?", ["Queens"], "not part of"),
    ("How many robberies in 2024 excluding Brooklyn?", ["Astoria"], "Did you mean"),  # another kind of place: the planner's own idea
    ("How many robberies were there in 2024?", FOUR, "Did you mean"),  # nothing was left out in the words
])
def test_contradictory_or_invented_areas_are_asked_about(cur, message, places, says):
    t = ask(cur, (message, form(places)))[0]
    assert t.outcome == "clarify" and t.table is None and t.query is None and says in t.answer


def test_a_named_area_is_never_taken_for_the_planners_list():
    keep = scope.without_written_out({"intent": "data", "places": ["Queens", "Bronx", "Staten Island"]}, "Robberies in Queens except Brooklyn")
    assert keep["places"] == ["Queens"]
    same = {"intent": "data", "places": ["Queens", "Bronx"]}
    assert scope.without_written_out(same, "Robberies in 2024") == same


# ── which records ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("message,plan,dataset,metric", [
    ("What percentage of robberies were in the subway?", {"metric": "share"}, "complaints", "share"),
    ("What percentage of robberies were at subway stations?", {"metric": "share", "dimensions": ["station"]}, "complaints", "share"),
    ("How many robberies were in the subway?", {"metric": "count"}, "complaints", "count"),
    ("Subway robberies by borough", {"metric": "count", "dimensions": ["borough"]}, "complaints", "count"),
    ("How many complaints per million riders were there?", {"metric": "count"}, "subway", "per_million_riders"),
    ("Complaints for every million subway riders in Queens", {"metric": "count", "dataset": "complaints"}, "subway", "per_million_riders"),
    ("Which station had the most complaints?", {"metric": "count", "dimensions": ["station"]}, "subway", "count"),
    ("Which subway station had the highest crime rate?", {"metric": "rate_per_100k", "dimensions": ["station"]}, "subway", "per_million_riders"),
    ("What share of complaints did each station have?", {"metric": "share", "dimensions": ["station"]}, "subway", "share"),  # declined: neither holds it
])
def test_the_measure_picks_the_records(message, plan, dataset, metric):
    out = semantic.normalize({"intent": "data", "dataset": "subway", "other_dataset": True, "crime_types": [], **plan}, message)
    assert (out["dataset"], out["metric"]) == (dataset, metric)
    if dataset == "complaints":
        assert out["subway_premises"] is True and not out["other_dataset"] and "station" not in out.get("dimensions", [])


@needs_pg
def test_subway_share_and_subway_rate_stay_apart(cur):
    share = ask(cur, ("What share of 2023 grand larcenies in Manhattan took place in the subway?",
                      form(["Manhattan"], GL, 2023, metric="share", dataset="subway", dims=["crime_type", B])))[0]
    assert right(share, one(GL, 2023, areas=[MN], measure="share", part={"subway": True})) is None and "riders" not in share.answer
    rate = ask(cur, ("How many complaints per million riders did Queens have in 2023?", form(["Queens"], None, 2023, metric="share")))[0]
    assert rate.table["columns"][-1] == "per_million_riders" and "per million riders" in rate.answer and "%" not in rate.answer
    typed = ask(cur, ("How many robberies per million riders were there in 2023?", form([], ROB, 2023, dataset="subway")))[0]
    assert typed.outcome == "unavailable" and typed.table is None  # the ridership figures have no crime type
    each = ask(cur, ("What share of robberies in 2023 did each subway station have?", form([], ROB, 2023, dataset="subway", metric="share", dims=["station"])))[0]
    assert each.outcome != "answered" and each.table is None


@needs_pg
def test_the_most_complaints_at_a_station_is_a_count(cur):
    t = ask(cur, ("Which subway station had the most complaints in 2024?", form([], None, dataset="subway", dims=["station"])))[0]
    shown = [r["complaints"] for r in t.table["rows"]]
    assert "per million" not in t.answer and shown == sorted(shown, reverse=True)
    cur.execute("SELECT max(complaints) FROM subway_station_stats WHERE year = 2024")
    assert shown[0] == cur.fetchone()[0]


# ── follow-ups keep the corrected limits ─────────────────────────────────────────────────

def then(places=(), **more):
    return {"places": list(places), "refers_to_previous_result": True, **more}


@needs_pg
def test_follow_ups_keep_what_was_corrected(cur):
    rate = form(["Bronx"], metric="rate_per_100k", dims=[B, "crime_type"], time_grain="year")
    a = ask(cur, ("What was the robbery rate per 100,000 residents in the Bronx in 2024?", rate), ("And in Queens?", then(["Queens"])),
            ("And in 2023?", then(**Y(2023))))
    for t, e in zip(a, (one(areas=[BX]), one(areas=[QN]), one(year=2023, areas=[QN])), strict=True):
        assert right(t, {**e, "types": [ROB], "measure": "rate"}) is None
    b = ask(cur, ("How many robberies in 2024 in every borough except Brooklyn?", form(FOUR, dims=[B])), ("And in 2023?", then(**Y(2023))),
            ("What about every borough except Queens?", then(["Manhattan", "Brooklyn", "Bronx", "Staten Island"])))
    for t, (year, out) in zip(b, ((2024, BK), (2023, BK), (2023, QN)), strict=True):
        assert right(t, one(ROB, year, areas=[x for x in (MN, BX, BK, QN, SI) if x != out])) is None and len(t.table["rows"]) == 4
    c = ask(cur, ("What percent of 2024 robberies in Queens were in the subway?", form(["Queens"], metric="share", dataset="subway")),
            ("What about Brooklyn?", then(["Brooklyn"])))
    for t, area in zip(c, (QN, BK), strict=True):
        assert right(t, one(ROB, areas=[area], measure="share", part={"subway": True})) is None
    p = ask(cur, ("Robberies in 2024 by precinct in Manhattan", form(["Manhattan"], dims=[P])), ("What about the 75th Precinct?", then(["75th Precinct"])),
            ("And Queens?", then(["Queens"])))
    assert right(p[1], one(ROB, areas=[(P, 75)])) is None
    assert right(p[2], one(ROB, areas=[QN], by=[P])) is None  # rows by precinct, as asked at the start
    for listed in ([], ["Manhattan", "Bronx", "Staten Island"]):
        d = ask(cur, ("How many robberies in Brooklyn in 2024?", form(["Brooklyn"], dims=[B])),
                ("What about every borough except Queens?", then(listed)))[-1]
        assert right(d, one(ROB, cuts=[QN])) is None or right(d, one(ROB, areas=[MN, BX, BK, SI])) is None
        assert "New York City except Queens" in d.answer
    d = ask(cur, ("How many robberies in the 75th Precinct in 2024?", form(["75th Precinct"])), ("What about every borough except Queens?", then()))[-1]
    assert right(d, one(ROB, areas=[MN, BX, BK, SI])) is None  # the precinct before it is not what is asked about now


# ── deliberately broken rules: each must be noticed ──────────────────────────────────────

def _form(cur, id_):
    test_live_form(cur, next(c for c in FORMS if c[0] == id_))


def _bare(dims):
    return lambda plan, *_a, **_k: {**plan, "dimensions": dims(plan)}


BROKEN = {
    "single values are never dropped": (semantic, "drop_single_values", lambda plan, *_a, **_k: plan, lambda cur: _form(cur, "A05")),
    "single values are never dropped, rate": (semantic, "drop_single_values", lambda plan, *_a, **_k: plan, lambda cur: _form(cur, "A18")),
    "every breakdown is dropped": (semantic, "drop_single_values", _bare(lambda _p: []), lambda cur: _form(cur, "A03")),
    "every area breakdown counts as one value": (semantic, "_holds_one", lambda d, *_a: d in semantic.AREA_DIMENSIONS, lambda cur:
                                                 test_a_real_breakdown_stays(["precinct"], [at(B, "Bronx")], {})),
    "the words are not read": (semantic, "asks_by", lambda *_a: False,
                               lambda cur: test_a_breakdown_in_the_words_stays("crime_type", "Show robberies in the Bronx by crime type")),
    "a written-out list is kept": (scope, "without_written_out", lambda plan, _m: plan, lambda cur: _form(cur, "A09")),
    "every list is taken for the planner's": (scope, "without_written_out", lambda plan, _m: {**plan, "places": []},
                                              lambda cur: test_contradictory_or_invented_areas_are_asked_about(cur, "How many robberies were there in 2024?", FOUR, "Did you mean")),
    "the exclusion is forgotten": (scope, "_read_cut", lambda *_a: None, lambda cur: _form(cur, "A09")),
    "a rate takes the whole city": (scope, "other_boroughs", lambda plan, _m: {**plan, "cut_places": []},
                                    lambda cur: test_a_rate_or_share_without_one_borough_is_that_of_the_others(cur)),
    "ridership answers a share": (semantic, "_counts_subway_records", lambda *_a: False, lambda cur: _form(cur, "A14")),
    "complaints answer a station question": (semantic, "_counts_subway_records", lambda p, *_a: p.get("dataset") == "subway",
                                             lambda cur: test_the_most_complaints_at_a_station_is_a_count(cur)),
}


@needs_pg
@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_rule_is_noticed(cur, monkeypatch, name):
    module, attribute, broken, check = BROKEN[name]
    check(cur)  # right as it is
    monkeypatch.setattr(module, attribute, broken)
    with pytest.raises((AssertionError, KeyError, TypeError)):
        check(cur)
