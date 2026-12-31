"""The supported-question contract, question by question, through the whole pipeline.

Needs a scratch PostgreSQL (RAG_TEST_PG_DSN): the made-up city in contract/world.py is loaded,
every turn runs the real planning checks, compiler, SQL, evidence and final gate, and the table
is compared with figures counted in plain Python (contract/reference.py). No model is called.
"""

import hashlib
import os
from pathlib import Path

import pytest
from contract import pipeline, reference, score, world
from contract.amendments import expected, others
from contract.everyday import ROUNDS, UNANSWERED
from contract.ordinary import EITHER as CUT_WORDINGS
from contract.ordinary import NECESSARY, ORDINARY
from contract.regressions import CASES, EITHER, EVERYDAY

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
FOLDER = Path(__file__).parent / "contract"
MAX_UNNECESSARY = 0.05


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def _wrong(turn, e) -> str | None:
    if turn.outcome != "answered":
        return f"not answered: {turn.answer[:160]}"
    return score.matches(turn, e, reference.answer(e))


def test_the_frozen_questions_have_not_changed():
    want = (FOLDER / "ordinary.sha256").read_text().split()[0]
    assert hashlib.sha256((FOLDER / "ordinary.py").read_bytes()).hexdigest() == want


@needs_pg
@pytest.mark.parametrize("case", ORDINARY, ids=lambda c: c[0])
def test_ordinary_question(cur, case):
    id_, turns, e = case
    assert _wrong(pipeline.converse(cur, turns)[-1], expected(id_, e)) is None


@needs_pg
def test_unnecessary_refusals_stay_under_the_limit(cur):
    """Reported apart from correctness: refusing ordinary questions is not a way to be right."""
    refused = [i for i, turns, _ in ORDINARY if pipeline.converse(cur, turns)[-1].outcome != "answered"]
    assert len(refused) <= MAX_UNNECESSARY * len(ORDINARY), refused


@needs_pg
@pytest.mark.parametrize("case", NECESSARY, ids=lambda c: c[0])
def test_necessary_refusal_gives_no_figure(cur, case):
    r = pipeline.converse(cur, case[1])[-1]
    assert r.outcome in ("clarify", "unavailable") and r.table is None and r.query is None
    assert not any(ch.isdigit() for ch in r.answer.replace("2024", "").replace("2006", "")) or "Precinct" in r.answer \
        or "District" in r.answer or "10027" in r.answer or "100 complaints" in r.answer or "Board 9" in r.answer


@needs_pg
@pytest.mark.parametrize("message,plan", CUT_WORDINGS, ids=lambda x: x if isinstance(x, str) else "")
def test_leaving_an_area_out_in_any_wording(cur, message, plan):
    r = pipeline.converse(cur, [(message, plan)])[-1]
    cuts = [("borough", "Brooklyn")] + ([("borough", "Queens")] if "Queens" in message else [])
    e = {"cuts": cuts, "types": ["Robbery"], "time_start": "2025-01-01", "time_end": "2025-12-31"}
    if "every borough" in message:  # the named boroughs that are left (contract/amendments.py)
        assert _wrong(r, {**e, **others("Brooklyn")}) is None and "Brooklyn" not in r.answer
    elif r.outcome == "answered":
        assert _wrong(r, e) is None and "except Brooklyn" in r.answer
    else:
        assert r.outcome == "clarify" and r.table is None


@needs_pg
@pytest.mark.parametrize("case", CASES + EVERYDAY, ids=lambda c: c[0])
def test_reviewed_failure(cur, case):
    id_, turns, e = case
    e = expected(id_, e)
    r = pipeline.converse(cur, turns)[-1]
    if e is None:
        assert r.outcome != "answered" and r.table is None and r.query is None
    elif isinstance(e, str):
        assert r.outcome == "answered"
        if e == "rate_split":  # districts across the borough line have no population for the part
            shown = {row["council_district"] for row in r.table["rows"]}
            assert shown and not shown & {"Council District 5", "Council District 8", "Council District 10"}
            assert "cross a borough line" in r.answer
        elif e == "with_city":
            assert {row["area"] for row in r.table["rows"]} == {"Brooklyn", "New York City"}
    elif isinstance(e, EITHER) and r.outcome != "answered":
        assert r.table is None
    else:
        assert _wrong(r, e) is None


# What the asker says about themselves: harmless only when the planner says so too (constraints.py).
ASIDES = {
    "I live near nobody I know, just tell me robberies in Queens 2025": "I live near nobody I know",
    "I run a shop in the Bronx and want to know how many burglaries the borough had in 2025": "I run a shop",
    "I heard crime is down. Is that right for the city in 2025?": "I heard",
}


@needs_pg
@pytest.mark.parametrize("message,plan", [q for r in ROUNDS for q in r], ids=lambda x: x if isinstance(x, str) else "")
def test_everyday_question_is_answered(cur, message, plan):
    if message in ASIDES:
        plan = {**plan, "constraints": [{"text": ASIDES[message], "kind": "aside"}]}
    r = pipeline.converse(cur, [(message, plan)])[-1]
    if message in UNANSWERED:
        assert r.outcome != "answered" and r.table is None
    else:
        assert r.outcome == "answered" and r.table and r.table["rows"], r.answer[:200]


@needs_pg
@pytest.mark.parametrize("message,plan,want", [
    ("Total crime in NYC 2024 vs 2023", {"comparison": "between_periods", "time_start": "2023-01-01",
                                             "time_end": "2024-12-31"},
     {"periods": [{"time_start": "2023-01-01", "time_end": "2023-12-31"},
                   {"time_start": "2024-01-01", "time_end": "2024-12-31"}]}),
    ("Of all robberies in 2025, what percentage were in Brooklyn?",
     {"places": ["Brooklyn"], "crime_types": ["Robbery"], "metric": "share", "time_start": "2025-01-01", "time_end": "2025-12-31"},
     {"types": ["Robbery"], "measure": "share", "part": {"areas": [("borough", "Brooklyn")]},
          "time_start": "2025-01-01", "time_end": "2025-12-31"}),
])
def test_wrong_answers_the_everyday_rounds_found(cur, message, plan, want):
    assert _wrong(pipeline.converse(cur, [(message, plan)])[-1], want) is None


@needs_pg
def test_split_district_rows_say_so(cur):
    case = next(c for c in ORDINARY if c[0] == "rank_districts_in_borough")
    rows = pipeline.converse(cur, case[1])[-1].table["rows"]
    named = [r["council_district"] for r in rows]
    assert "Council District 8 (inside Manhattan)" in named and "Council District 2" in named
