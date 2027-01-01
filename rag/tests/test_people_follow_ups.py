"""A follow-up about who is counted, through the whole agent on made-up records. Every expected figure is
counted straight from the records, by a query written here. Each rule also has a seeded defect it must catch."""

import os

import psycopg
import pytest
from contract import pipeline, world

from nyc_crime_rag import constraints, counted, semantic

DSN = os.environ.get("RAG_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
BASE = {"places": ["Brooklyn"], "crime_types": ["Robbery"], "time_start": "2023-01-01", "time_end": "2023-12-31", "about_people": True}
ARRESTS = BASE | {"dataset": "arrests", "about_arrests": True}
VICTIMS = BASE | {"dataset": "demographics", "role": "victim"}
FIRST = {
    ("arrests", "Female"): "How many women were arrested for robbery in Brooklyn in 2023?",
    ("arrests", "Male"): "How many men were arrested for robbery in Brooklyn in 2023?",
    ("victims", "Female"): "How many robbery victims were there in Brooklyn in 2023, women only?",
}


@pytest.fixture(scope="module")
def cur():
    with psycopg.connect(DSN, autocommit=True) as c, c.cursor() as k:
        world.load(k)
        yield k


def count(cur, records, sex=None, age=None, by=None):
    table, n, s, a = ("arrests", "count(*)", '"PERP_SEX"', '"AGE_GROUP"') if records == "arrests" else ("complaint_demographics", "sum(complaints)", "sex", "age_group")
    where = "\"CRIME_TYPE_CLEAN\"='Robbery' AND \"BOROUGH\"='Brooklyn' AND \"YEAR\"=2023" if records == "arrests" else \
        "crime_type_clean='Robbery' AND borough='Brooklyn' AND year=2023 AND role='victim'"
    where += f" AND {s} IN ('{sex}','{sex[0]}')" if sex else ""
    where += f" AND {a}='{age}'" if age else ""
    cur.execute(f"SELECT {n} FROM {table} WHERE {where}" + (f" GROUP BY {s if by == 'sex' else a}" if by else ""))
    return sorted(int(r[0]) for r in cur.fetchall())


def figures(turn):
    return sorted(int(v) for r in (turn.table or {"rows": []})["rows"] for v in r.values() if isinstance(v, int | float))


def talk(cur, records, sex, *messages, **form):
    first = (ARRESTS if records == "arrests" else VICTIMS) | {"sex": sex}
    return pipeline.converse(cur, [(FIRST[records, sex], first), *((m, first | {"refers_to_previous_result": True} | form) for m in messages)])


CASES = [
    ("Female", "By sex?", {"by": "sex"}), ("Female", "Both men and women.", {"by": "sex"}), ("Female", "What about people under 18?", {"age": "<18"}),
    ("Female", "Only those under 18", {"sex": "Female", "age": "<18"}), ("Female", "And men?", {"sex": "Male"}), ("Female", "Any gender", {}), ("Male", "¿Y por sexo?", {"by": "sex"}),
]


@pytest.mark.parametrize("records", ["arrests", "victims"])
@pytest.mark.parametrize("sex,message,want", CASES)
def test_a_follow_up_replaces_who_was_counted(cur, records, sex, message, want):
    if (records, sex) not in FIRST:
        pytest.skip("no such first question")
    assert figures(talk(cur, records, sex, message)[-1]) == count(cur, records, **want)


def test_rows_by_sex_after_two_changes_hold_everybody(cur):
    turns = talk(cur, "arrests", "Female", "And men?", "By sex?")
    assert figures(turns[1]) == count(cur, "arrests", sex="Male") and figures(turns[2]) == count(cur, "arrests", by="sex")


@pytest.mark.parametrize("records,message", [("arrests", "And suspects?"), ("arrests", "Were any of them victims?"), ("victims", "Were any of them arrested?")])
def test_records_that_are_not_linked_are_asked_about_and_then_kept(cur, records, message):
    asked, then = talk(cur, records, "Female", message, "And men?")[1:]
    assert asked.outcome == "clarify" and not asked.table and asked.answer.endswith("?") or asked.outcome == "clarify" and "separate records" in asked.answer
    # never the other records: the men of the same ones, or the open question again (an earlier limit stands until taken back)
    assert figures(then) == count(cur, records, sex="Male") or then.outcome == "clarify" and not then.table


@pytest.mark.parametrize("dims", [["crime_type"], ["borough", "crime_type", "sex"], ["sex"]])
def test_a_how_many_question_gets_one_total_whatever_rows_the_planner_adds(cur, dims):
    q = "How many people were arrested for robbery in Brooklyn in 2023?"
    assert figures(pipeline.converse(cur, [(q, ARRESTS | {"dimensions": dims})])[0]) == count(cur, "arrests")


@pytest.mark.parametrize("message,dims,left", [
    ("Arrests by sex in Brooklyn", ["sex", "crime_type"], ["sex"]), ("How many robberies by month and borough?", ["month", "borough"], ["month", "borough"]),
    ("How many robberies, which precincts?", ["precinct"], ["precinct"]), ("How many men and women were arrested?", ["sex"], ["sex"]),
    ("Robberies by month for 2023 and 2024", ["year", "month"], ["year", "month"]),  # never two years in one month
    ("Show crime types by borough", ["borough", "crime_type"], ["borough", "crime_type"]),
])
def test_rows_the_words_ask_for_stay(message, dims, left):
    assert semantic.drop_unasked({"intent": "data", "metric": "count", "dimensions": dims}, message)["dimensions"] == left


def test_suspects_arrested_are_people_arrested(cur):
    q = "How many robbery suspects were arrested in Brooklyn in 2023?"
    assert figures(pipeline.converse(cur, [(q, ARRESTS | {"role": "suspect"})])[0]) == count(cur, "arrests")


def test_new_before_a_crime_is_a_limit_and_new_york_is_not(cur):
    plan = {"crime_types": ["Burglary"], "time_start": "2023-01-01", "time_end": "2023-12-31", "places": ["Brooklyn"]}
    got = pipeline.converse(cur, [("How many new burglaries were reported in Brooklyn in 2023?", plan)])[0]
    assert got.outcome == "clarify" and "new" in got.answer
    assert pipeline.converse(cur, [("How many burglaries were reported in Brooklyn, New York in 2023?", plan)])[0].outcome == "answered"


DEFECTS = {
    "the old sex stays": (counted, "change", lambda merged, _m: [], lambda cur: test_rows_by_sex_after_two_changes_hold_everybody(cur)),
    "records are taken for linked": (counted, "links", lambda *_a: False, lambda cur: test_records_that_are_not_linked_are_asked_about_and_then_kept(cur, "victims", "Were any of them arrested?")),
    "suspects are never unclear": (counted, "unclear", lambda *_a: False, lambda cur: test_records_that_are_not_linked_are_asked_about_and_then_kept(cur, "arrests", "And suspects?")),
    "added rows stay": (semantic, "drop_unasked", lambda plan, *_a, **_k: plan, lambda cur: test_a_how_many_question_gets_one_total_whatever_rows_the_planner_adds(cur, ["sex"])),
    "all rows go": (semantic, "_one_figure", lambda *_a: True, lambda _cur: test_rows_the_words_ask_for_stay("How many robberies, which precincts?", ["precinct"], ["precinct"])),
    "applied words are unknown": (counted, "spans", lambda _m: [], lambda cur: test_a_follow_up_replaces_who_was_counted(cur, "arrests", "Female", "Any gender", {})),
    "new is ignored": (constraints, "check", lambda *_a, **_k: [], lambda cur: test_new_before_a_crime_is_a_limit_and_new_york_is_not(cur)),
}


@pytest.mark.parametrize("name", DEFECTS)
def test_a_broken_rule_is_noticed(cur, monkeypatch, name):
    module, attribute, broken, check = DEFECTS[name]
    check(cur)  # passes as it is
    monkeypatch.setattr(module, attribute, broken)
    with pytest.raises(AssertionError):
        check(cur)
