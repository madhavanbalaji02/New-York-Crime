"""What reaches the visitor: written answers must name what their query covers, stored answers are
replayed only for the same request, a missing border map gives no figure, and no model writes a
query. Written answers here carry a correct figure and a correct claim; only the words are wrong."""

import ast
import asyncio
import json
import os
import re
from pathlib import Path

import pytest
from contract import pipeline, world

import nyc_crime_rag
from nyc_crime_rag import agent, answer_cache, api, prompts, scope, semantic

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
SRC = Path(nyc_crime_rag.__file__).parent
Y25 = {"time_start": "2025-01-01", "time_end": "2025-12-31"}
ROB = {"crime_types": ["Robbery"], **Y25}


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def _writer(sentence: str, column: str):
    """Writes `sentence` with the real figure of row 0 in place of {n}, and a valid claim for it."""
    def write(user: str) -> str:
        qid = re.search(r'"query_id": "(q_[0-9a-f]{10})"', user)[1]
        n = int(re.search(rf'"row_id": "r0"[^}}]*"{column}": (\d+)', user)[1])
        claim = {"claim_type": "metric_value", "metric": column, "value": n, "unit": column, "dimensions": {},
                 "evidence": {"query_id": qid, "row_id": "r0", "column": column}}
        return sentence.format(n=f"{n:,}") + "\n" + prompts.META_MARKER + "\n" + json.dumps(
            {"claims": [claim], "chart": None})
    return write


WOMEN = {"dataset": "arrests", "about_arrests": True, "sex": "Female", **Y25}
CASES = [
    # (message, plan, column, the words that are right, the words that mislead)
    ("How many robberies were there in the 14th Precinct in 2025?", {"places": ["14th Precinct"], **ROB},
     "complaints", "The Midtown South Precinct had {n} robberies in 2025.",
     ["New York City had {n} robberies in 2025.", "Manhattan had {n} robberies in 2025.",
      "The 25th Precinct had {n} robberies in 2025."]),
    ("How many robberies were there in 2025 outside Brooklyn?", {"places": ["Brooklyn"], **ROB},
     "complaints", "There were {n} robberies in 2025 in New York City except Brooklyn.",
     ["There were {n} robberies in New York City in 2025.", "Brooklyn had {n} robberies in 2025.",
      "There were {n} robberies in 2025 in New York City except Queens."]),
    ("How many robberies did Brooklyn and Queens have combined in 2025?", {"places": ["Brooklyn", "Queens"], **ROB},
     "complaints", "Brooklyn and Queens had {n} robberies combined in 2025.", ["Brooklyn had {n} robberies in 2025."]),
    ("How many robberies were in the subway in 2025?", {"subway_premises": True, **ROB},
     "complaints", "There were {n} robberies in the subway in 2025.", ["There were {n} robberies in 2025."]),
    ("How many robberies were there in 2025?", ROB,
     "complaints", "There were {n} robberies in New York City in 2025.",
     ["There were {n} robberies in the subway in 2025.", "Queens had {n} robberies in 2025."]),
    ("How many women were arrested in 2025?", WOMEN,
     "arrests", "There were {n} arrests of women in New York City in 2025.", ["There were {n} arrests in New York City in 2025."]),
    ("How many attempted robberies were there in 2025?", {"completed": False, **ROB},
     "complaints", "There were {n} attempted robberies in New York City in 2025.",
     ["There were {n} robberies in New York City in 2025."]),
    ("How many misdemeanors were there in Queens in 2025?", {"places": ["Queens"], "law_category": "Misdemeanor", **Y25},
     "complaints", "Queens had {n} misdemeanor complaints in 2025.", ["Queens had {n} complaints in 2025."]),
]


@needs_pg
@pytest.mark.parametrize("message,plan,column,right,_wrong", CASES, ids=[c[0] for c in CASES])
def test_a_correctly_labelled_answer_is_shown_as_written(cur, message, plan, column, right, _wrong):
    r = pipeline.converse(cur, [(message, plan)], writer=_writer(right, column))[-1]
    assert r.status == "passed", r.problems
    assert r.answer.startswith(right.split("{")[0])


@needs_pg
@pytest.mark.parametrize("message,plan,column,sentence", [
    (m, p, c, w) for m, p, c, _r, wrong in CASES for w in wrong], ids=lambda x: x if isinstance(x, str) else "")
def test_a_misleading_label_is_never_shown(cur, message, plan, column, sentence):
    r = pipeline.converse(cur, [(message, plan)], writer=_writer(sentence, column))[-1]
    assert r.status == "data_only", r.answer
    assert sentence.split("{n}")[1].strip(" .") not in r.answer
    if plan is WOMEN:
        assert "Only: women and girls" in r.answer
    if "completed" in plan:
        assert "Only: attempted crimes" in r.answer


@needs_pg
def test_border_questions_give_no_figure_while_the_border_map_is_down(cur):
    plan = {"places": ["75th Precinct"], "requires_graph_relationships": True, "dimensions": ["precinct"], **ROB}
    message = "How many robberies did the precincts bordering the 75th have in 2025?"
    down = pipeline.converse(cur, [(message, plan)], graph_down=True)[-1]
    assert down.outcome == "unavailable" and down.table is None and down.query is None
    assert not re.search(r"\d{2,}(?!th)", down.answer)
    assert pipeline.converse(cur, [(message, plan)])[-1].outcome == "answered"


@needs_pg
def test_partial_years_and_the_two_sides_of_a_share_are_explained(cur):
    r = pipeline.converse(cur, [("How many robberies were there each year in the past five years?",
                                 {"crime_types": ["Robbery"], "dimensions": ["year"]})])[-1]
    assert "2021 is counted from 2021-11-28 only, not the whole year." in r.answer
    r = pipeline.converse(cur, [("What share of robberies were in Brooklyn in 2025?",
                                 {"places": ["Brooklyn"], "metric": "share", **ROB})])[-1]
    assert "Part: in Brooklyn. Whole: all complaint records (Robbery)." in r.answer


# ── stored answers ───────────────────────────────────────────────────────────────────────


@needs_pg
@pytest.mark.parametrize("asked,other", [
    ("How many robberies were there in the 14th Precinct in 2025?",
     ["How many robberies were there in the 25th Precinct in 2025?", "How many robberies were there in the 14th and 25th Precincts in 2025?",
      "How many robberies were in the subway in the 14th Precinct in 2025?"]),
    ("How many robberies were there in 2025?",
     ["How many robberies were there in Queens in 2025?", "How many robberies were there in 2025 except in Queens?",
      "How many robberies were there in the subway in 2025?", "How many robberies were there near schools in 2025?"]),
])
def test_a_stored_answer_is_replayed_only_for_what_it_covers(cur, asked, other):
    plan = {"places": ["14th Precinct"] if "14th" in asked else [], **ROB}
    last = pipeline.converse(cur, [(asked, plan)])[-1].final["last"]
    assert last.get("covers") and scope.replayable(asked, last)
    assert [m for m in other if scope.replayable(m, last)] == []


def test_a_stored_answer_without_a_record_of_what_it_covers_is_not_replayed_for_a_place():
    assert not scope.replayable("How many robberies were there in Queens in 2025?", {"semantic": {}, "places": []})


# ── no model writes a query ──────────────────────────────────────────────────────────────


def _calls(fn: ast.AST) -> set[str]:
    return {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}


def test_no_function_both_calls_a_model_and_runs_a_query():
    runs = {"postgres.fetch", "fetch", "read_cypher", "conn.execute", "cur.execute"}
    models = {"llm.invoke", "llm.stream_text", "llm.chat_model"}
    for path in SRC.glob("*.py"):
        for fn in ast.walk(ast.parse(path.read_text())):
            if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                calls = _calls(fn)
                assert not (calls & runs and calls & models), f"{path.name}:{fn.name}"


def test_models_are_asked_only_to_plan_and_to_write_the_answer():
    tree = ast.parse((SRC / "agent.py").read_text())
    asks = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef)
            and _calls(fn) & {"llm.invoke", "llm.stream_text"}}
    assert asks == {"plan_node", "_write"}


def test_every_query_text_in_the_chat_is_compiled_or_a_constant():
    """`fetch` in the agent runs the compiler's SQL only; `read_cypher` is given constants."""
    tree = ast.parse((SRC / "agent.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "postgres.fetch":
            assert ast.unparse(n.args[1]) == "compiled.sql"
    assert not [n for n in dir(prompts) if re.search("SQL|CYPHER|GRAPH_SCHEMA", n)]
    assert not [p.name for p in (SRC / "prompts").iterdir() if "sql" in p.name or "cypher" in p.name]


def test_no_model_text_is_ever_run_by_the_graph_reader():
    """The one graph query for borders is fixed text with the area as a parameter."""
    from nyc_crime_rag.tools import neighbors

    assert set(neighbors.QUERIES) == {"precinct", "neighborhood", "council_district"}
    assert all("ADJACENT_TO" in q and "$id" in q for q in neighbors.QUERIES.values())


# ── found by removing one safeguard at a time ────────────────────────────────────────────


@needs_pg
def test_a_share_with_an_unclear_whole_is_asked_about(cur):
    r = pipeline.converse(cur, [("Share of robberies in Brooklyn 2025",
                                 {"places": ["Brooklyn"], "metric": "share", **ROB})])[-1]
    assert r.outcome == "clarify" and r.table is None and "whole" in r.answer


@needs_pg
def test_the_top_few_of_a_range_are_only_those(cur):
    r = pipeline.converse(cur, [("Of precincts 40 to 52, which three had the biggest increase in robberies from 2024 to 2025?", {
        "places": [f"{n}th Precinct" for n in range(40, 53)], "crime_types": ["Robbery"], "dimensions": ["precinct"],
        "comparison": "between_periods", "sort": "desc", "top_n": 3, "time_start": "2024-01-01",
        "time_end": "2025-12-31"})])[-1]
    rows = r.table["rows"]
    changes = [x["complaints_change"] for x in rows]
    assert len(rows) == 3 and changes == sorted(changes, reverse=True)


@needs_pg
def test_the_top_two_of_three_named_precincts_are_only_those(cur):
    r = pipeline.converse(cur, [("Which two of the 14th, 25th and 40th Precincts had the most robberies in 2025?", {
        "places": ["14th Precinct", "25th Precinct", "40th Precinct"], "dimensions": ["precinct"], "sort": "desc",
        "top_n": 2, **ROB})])[-1]
    counts = [x["complaints"] for x in r.table["rows"]]
    assert len(counts) == 2 and counts == sorted(counts, reverse=True)


@needs_pg
def test_an_area_and_the_borough_around_it_are_never_added_up(cur):
    out = pipeline.converse(cur, [("Compare robberies in the 75th Precinct and Brooklyn in 2025",
                                   {"places": ["75th Precinct", "Brooklyn"], "comparison": "between_areas", **ROB})])[-1]
    ev = agent.build_evidence(out.final)
    figures = {r["area"]: r["complaints"] for r in out.table["rows"]}
    assert set(figures) == {"75th Precinct", "Brooklyn"}
    assert "total" not in (ev.summary.get("complaints") or {}) and str(sum(figures.values())) not in json.dumps(ev.summary)


@needs_pg
def test_a_subway_figure_says_subway_only_when_code_writes_the_answer(cur):
    r = pipeline.converse(cur, [("How many robberies were in the subway in 2025?", {"subway_premises": True, **ROB})])[-1]
    assert r.status == "data_only" and "Location: subway only" in r.answer


@needs_pg
@pytest.mark.parametrize("message,plan", [
    ("How many robberies were there in Queens in 2025?", {"places": ["Queens"], **ROB}),
    ("How many robberies were there in 2025 except in Brooklyn?", {"places": ["Brooklyn"], **ROB}),
    ("How many robberies were in the subway in 2025?", {"subway_premises": True, **ROB}),
])
def test_the_final_gate_stops_a_query_that_lost_its_limit(cur, message, plan):
    """Even if every earlier step failed: the compiler is replaced by one that forgets the limit."""
    real = agent.compile_plan

    def forgets(plan, places, ctx, **kw):
        return real({**plan, "subway_premises": None, "area_mode": "each"}, [], ctx, **kw)

    r = pipeline.converse(cur, [(message, plan)], patch=[(agent, "compile_plan", forgets)])[-1]
    assert r.outcome == "query_error" and r.table is None and r.query is None
    assert "I couldn't confirm a figure" in r.answer


@needs_pg
def test_that_precinct_is_asked_about_when_no_precinct_was_named(cur):
    turns = [("How many robberies were there in Queens in 2025?", {"places": ["Queens"], **ROB}),
             ("What percentage of arrests were women in that precinct in 2025?",
              {"dataset": "arrests", "about_arrests": True, "metric": "share", "sex": "Female", **Y25})]
    r = pipeline.converse(cur, turns)[-1]
    assert r.outcome == "clarify" and "precinct" in r.answer.lower() and r.table is None


def test_every_plan_field_and_area_role_is_part_of_the_cache_key():
    base = {**semantic.SemanticFields().model_dump(), **semantic.DerivedFields().model_dump()}
    here, cut = pipeline.place("borough", "Queens"), {**pipeline.place("borough", "Queens"), "cut": True}
    keys = [answer_cache.plan_hash(base, [here]), answer_cache.plan_hash(base, [cut]), answer_cache.plan_hash(base, [])]
    for name in base:
        if name not in answer_cache.PLAN_TEXT:
            keys.append(answer_cache.plan_hash({**base, name: "changed"}, [here]))
    assert len(set(keys)) == len(keys) and len(keys) > 20


def test_the_reply_path_checks_what_a_stored_answer_covers(monkeypatch):
    events = [{"event": "token", "data": "There were 999 robberies in New York City in 2025."}]
    last = {"covers": scope.Covered(city=True).as_dict(), "semantic": {}, "places": []}
    sent, saved = [], []

    async def get_answer(*_a, **_k):
        return events, {"answer": events[0]["data"]}, last

    class Graph:
        async def aupdate_state(self, *a, **_k):
            saved.append(a)

    class Channel:
        async def send(self, e):
            sent.append(e)

    monkeypatch.setattr(api.answer_cache, "get_answer", get_answer)
    monkeypatch.setattr(api, "settings", lambda: type("S", (), {"groq_model": "m"}))
    monkeypatch.setattr(api, "app_state", {"cp_pool": None, "graph": Graph()})

    def replay(message):
        return asyncio.run(api._replay_cached(message, {}, Channel(), [], {"dataset_version": "v"}))

    assert replay("How many robberies were there in Queens in 2025?") is False and not sent and not saved
    assert replay("How many robberies were there in 2025?") is True and sent == events and saved
