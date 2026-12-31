"""Scope preservation through the whole agent: planner, resolver, compiled, model-written and graph
queries, the fallback answer and follow-ups, with fakes for every model and data call."""

from types import SimpleNamespace

import pytest
from plans import BRONX, BROOKLYN, CTX, area

from nyc_crime_rag import agent, scope, semantic
from nyc_crime_rag.knowledge.lookup import direct_reference
from nyc_crime_rag.tools import places as place_tools

pytestmark = pytest.mark.asyncio
P14 = area("precinct", 14, "Midtown South Precinct") | {"mentioned": "14th Precinct"}
P75 = area("precinct", 75, "75th Precinct")
Y23 = {"time_start": "2023-01-01", "time_end": "2023-12-31"}
Q14 = 'SELECT count(*) AS n FROM crime_incidents WHERE "PRECINCT" = 14'
CITY = "SELECT count(*) AS n FROM crime_incidents"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    sent = []
    monkeypatch.setattr(agent, "emit", lambda kind, data: sent.append((kind, data)))
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="a", max_query_attempts=3))

    async def ctx():
        return CTX

    async def nothing(*a, **k):
        return {"examples": [], "glossary": [], "profiles": []}

    async def resolve(_read, name):
        d = direct_reference(name)
        if not d:
            return {"primary": None}
        kind = {"Precinct": "precinct", "Borough": "borough", "CouncilDistrict": "council_district",
                "Neighborhood": "neighborhood"}[d[0]]
        v = next(iter(d[2].values()))
        return {"primary": area(kind, v, "Midtown South Precinct" if v == 14 else str(v) if kind == "borough"
                                else scope.label((kind, v)).removeprefix("the "))["primary"], "candidates": []}

    async def no_building(_name):
        return None

    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "_retrieve", nothing)
    monkeypatch.setattr(agent, "aresolve_place", resolve)
    monkeypatch.setattr(place_tools, "geocode", no_building)
    return sent


def planner(monkeypatch, **raw):
    async def invoke(_model, _messages):
        return agent.Plan(**({"places": [], "crime_types": [], "intent": "data",
                              "standalone_question": "q"} | raw))

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
        with_structured_output=lambda *a, **k: None))


def last(ask, places, **kw):
    plan = semantic.normalize({**semantic.SemanticFields().model_dump(), "intent": "data", "buildings": [],
                               "standalone_question": ask, "crime_types": ["Robbery"], **Y23,
                               "places": [p["mentioned"] for p in places], **kw}, ask)
    return {"semantic": plan, "places": places, "dataset_version": CTX["dataset_version"]}


async def ask(monkeypatch, message, previous=None, **raw):
    """The plan, its resolved places and the route for one message."""
    planner(monkeypatch, **raw)
    state = {"message": message, "turns": [{}] if previous else []} | ({"last": previous} if previous else {})
    state |= await agent.plan_node(state)
    state |= await agent.route_node(state)
    return state


def keys(state):
    return {scope.key_of(p) for p in state["places"]}


async def test_a_precinct_the_planner_dropped_reaches_the_query(monkeypatch):
    s = await ask(monkeypatch, "List the number of robberies in the 14th Precinct for June 2025",
                  crime_types=["Robbery"], time_start="2025-06-01", time_end="2025-06-30")
    assert keys(s) == {("precinct", 14)} and s["route"] == "compiled"


# ── follow-ups ──

BX = last("Robberies in the Bronx in 2023", [BRONX])
B14 = last("Robberies in the 14th Precinct in 2023", [P14])
SUB = last("Subway robberies in the Bronx in 2023", [BRONX], subway_premises=True)


@pytest.mark.parametrize("message,previous,want,subway", [
    ("Only the ones in the subway.", BX, {("borough", "Bronx")}, True),
    ("How many of those were in the subway?", BX, {("borough", "Bronx")}, True),
    ("What about 2022?", B14, {("precinct", 14)}, False),
    ("What about 2022?", SUB, {("borough", "Bronx")}, True),
    ("How many burglaries were there?", B14, {("precinct", 14)}, False),
    ("What about the 75th Precinct?", B14, {("precinct", 75)}, False),
    ("What about BK?", BX, {("borough", "Brooklyn")}, False),
    ("Compare it with the 75th Precinct", B14, {("precinct", 14), ("precinct", 75)}, False),
    ("And Brooklyn as well", BX, {("borough", "Bronx"), ("borough", "Brooklyn")}, False),
    ("What about citywide?", BX, set(), False),
    ("Now for all locations, not just the subway", SUB, {("borough", "Bronx")}, False)])
async def test_follow_ups_keep_or_change_only_what_they_name(monkeypatch, message, previous, want, subway):
    s = await ask(monkeypatch, message, previous)
    assert s["route"] == "compiled", s["plan"].get("clarification")
    assert keys(s) == want and bool(s["plan"]["subway_premises"]) is subway


@pytest.mark.parametrize("message", ["And outside the Bronx?", "What about the other boroughs?", "And the others?",
                                     "Only the ones in bars", "Now without the subway"])
async def test_follow_ups_that_cannot_be_applied_are_asked_about(monkeypatch, message):
    s = await ask(monkeypatch, message, BX)
    assert s["route"] == "clarify" and s["plan"]["clarification"]


async def test_that_precinct_without_a_precinct_is_asked_about(monkeypatch):
    s = await ask(monkeypatch, "How many shootings did that precinct have in 2023?", BX)
    assert s["route"] == "clarify" and "precinct" in s["plan"]["clarification"]


# ── model-written SQL ──


async def run_sql(monkeypatch, replies, places=(P14,), message="Robberies in the 14th Precinct?", rows=None, **plan):
    prompts, ran, replies = [], [], list(replies)

    async def invoke(_model, messages):
        prompts.append(messages[-1].content)
        return SimpleNamespace(content=replies[min(len(prompts), len(replies)) - 1])

    class Conn:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return None

    async def fetch(_conn, sql, params=None):
        ran.append(sql)
        return ["n"], rows if rows is not None else [{"n": 1397}], False

    async def fine(*a):
        return None

    async def schema():
        return ""

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(agent.postgres, "fetch_schema", schema)
    monkeypatch.setattr(agent.postgres, "explain", fine)
    monkeypatch.setattr(agent.postgres, "connection", lambda *a: Conn())
    monkeypatch.setattr(agent.postgres, "fetch", fetch)
    state = {"message": message, "places": list(places), "context": CTX, "turns": [], "route": "compiled",
             "plan": semantic.normalize({**semantic.SemanticFields().model_dump(), "intent": "data",
                                         "standalone_question": message, "places": [], "wants_chart": "no",
                                         "crime_types": ["Robbery"], **plan}, message)}
    state |= await agent.sql_analyst(state)
    return state, prompts, ran


async def no_model(*a, **k):
    raise AssertionError("no answer may be written")


async def test_model_sql_that_drops_the_precinct_is_sent_back_and_corrected(monkeypatch):
    s, prompts, _ = await run_sql(monkeypatch, [CITY, Q14])
    assert s["query"] == Q14 and len(prompts) == 2 and "14th Precinct" in prompts[1]
    assert scope.check_turn(s) == []


async def test_model_sql_that_keeps_dropping_it_gives_a_limitation_and_no_figure(monkeypatch, fakes):
    s, _, ran = await run_sql(monkeypatch, [CITY])
    monkeypatch.setattr(agent, "_write", no_model)
    out = await agent.answer(s)
    assert len(ran) == 3 and out["outcome"] == "query_error" and out["outcome"] not in agent.COMMIT_OUTCOMES
    assert out["validation"]["status"] == "scope_violation"
    assert "14th Precinct" in out["answer"] and "1,397" not in out["answer"] and "1397" not in str(fakes)
    assert not {"table", "query", "chart"} & {k for k, _ in fakes} and out["rows"] == []


async def test_model_sql_that_drops_the_subway_is_refused(monkeypatch):
    s, _, _ = await run_sql(monkeypatch, [Q14], subway_premises=True)
    monkeypatch.setattr(agent, "_write", no_model)
    assert "subway" in (await agent.answer(s))["answer"]


async def test_an_empty_result_for_the_wrong_scope_is_not_reported_as_no_data(monkeypatch):
    s, _, _ = await run_sql(monkeypatch, [Q14.replace("14", "41")], rows=[])
    monkeypatch.setattr(agent, "_write", no_model)
    text = (await agent.answer(s))["answer"].lower()
    assert "couldn't confirm" in text and "no data" not in text and "no records" not in text


async def test_an_empty_result_for_the_right_scope_is_still_answered(monkeypatch):
    s, _, _ = await run_sql(monkeypatch, [Q14], rows=[])

    async def write(_system, _user):
        return "No robberies were recorded in the 14th Precinct.", {"claims": []}, []

    monkeypatch.setattr(agent, "_write", write)
    assert (await agent.answer(s))["validation"]["status"] == "passed"


# ── the other routes ──


async def test_a_graph_query_without_the_precinct_falls_back_to_sql(monkeypatch):
    async def invoke(_model, _messages):
        return SimpleNamespace(content="MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct) RETURN p.name AS name, count(c) AS n")

    async def read(_cypher, *_a):
        return [{"name": "75th Precinct", "n": 5}]

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(agent, "read_cypher", read)
    out = await agent.graph_analyst({"plan": {"standalone_question": "q"}, "context": CTX, "places": [P14],
                                     "unresolved_places": []})
    assert out.get("fallback") and "rows" not in out


def answered(message, places, query, language="sql", rows=None, route="compiled", **plan):
    rows = rows if rows is not None else [{"n": 1397}]
    return {"message": message, "places": places, "query": query, "language": language, "rows": rows,
            "columns": list(rows[0]) if rows else [], "context": CTX, "route": route, "outcome": "answered",
            "turns": [], "plan": {"intent": "data", "standalone_question": message, "wants_chart": "no", **plan}}


@pytest.mark.parametrize("state", [
    answered("Robberies in the 14th Precinct?", [], CITY),  # dropped by every earlier step
    answered("Robberies in the 14th Precinct?", [P75], Q14.replace("14", "75")),
    answered("Robberies in the 14th Precinct and Brooklyn?", [P14], Q14),
    answered("Robberies in the 14th Precinct?", [P14], CITY),
    answered("Robberies in the Bronx subway?", [BRONX], CITY + " WHERE \"BOROUGH\" = 'Bronx'"),
    answered("Robberies outside Brooklyn?", [BROOKLYN], CITY + " WHERE \"BOROUGH\" = 'Brooklyn'"),
    answered("Robberies in 2023?", [], CITY + " WHERE \"BOROUGH\" = 'Queens'"),
    answered("Bordering the 14th Precinct?", [P14], "MATCH (p:Precinct) RETURN p.name AS n", "cypher", route="graph"),
    answered("Forecast for Queens and Brooklyn", [BROOKLYN], "forecast source=x", "forecast",
             [{"area": "Brooklyn", "date": "2026-12-09", "predicted_crimes": 1.0}], "forecast", intent="forecast"),
    answered("Forecast for Brooklyn", [BROOKLYN], "forecast source=x", "forecast",
             [{"area": "New York City", "date": "2026-12-09", "predicted_crimes": 1.0}], "forecast", intent="forecast"),
    answered("Hourly pattern in Brooklyn and the Bronx", [BROOKLYN, BRONX], "SELECT 1", route="pattern"),
    answered("Arrests per 100 complaints in the subway in Brooklyn", [BROOKLYN], CITY + " WHERE \"BOROUGH\" = 'Brooklyn'",
             subway_premises=True)])
async def test_the_last_check_withholds_any_answer_with_another_scope(monkeypatch, fakes, state):
    monkeypatch.setattr(agent, "_write", no_model)
    out = await agent.answer(state)
    assert out["validation"]["status"] == "scope_violation" and "1,397" not in out["answer"]
    assert "table" not in {k for k, _ in fakes}


async def test_a_written_answer_that_widens_or_moves_the_scope_becomes_data_only(monkeypatch):
    async def write(_system, _user):
        return "The 75th Precinct had robberies too.", {"claims": []}, []

    monkeypatch.setattr(agent, "_write", write)
    out = await agent.answer(answered("Robberies in the 14th Precinct?", [P14], Q14))
    assert out["validation"]["status"] == "data_only" and "75th" not in out["answer"]
    assert "Midtown South Precinct" in out["answer"]
