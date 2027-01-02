"""Multi-turn follow-ups, multi-area forecasts and the validated answer loop (no model, no
database: the LLM, retrieval and data calls are replaced with fakes)."""

import datetime as dt
import re
from types import SimpleNamespace

import pytest
from plans import BRONX, BROOKLYN, CASES, CTX, FOLLOW_UPS, MANHATTAN, P75, QUEENS, area

from nyc_crime_rag import agent, semantic
from nyc_crime_rag.compiler import Compiled, compile_plan
from nyc_crime_rag.forecast_slots import Coverage

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics"))

    async def ctx():
        return CTX

    async def no_retrieval(*a, **k):
        return {"examples": [], "glossary": [], "profiles": []}

    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "_retrieve", no_retrieval)


def _planner(monkeypatch, raw: dict):
    """The LLM planner returns `raw` (as a Plan) for the next message."""
    async def invoke(_model, _messages):
        return agent.Plan(**({"places": [], "crime_types": []} | raw))

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
        with_structured_output=lambda *a, **k: None))


def _last(case_id: str) -> dict:
    raw, places, _r, _e = CASES[case_id]
    plan = semantic.normalize(semantic.SemanticFields().model_dump()
                              | {"places": [], "crime_types": []} | raw,
                              raw["standalone_question"])
    return {"semantic": plan, "places": places, "dataset_version": CTX["dataset_version"]}


# ── follow-ups ──


@pytest.mark.parametrize("case_id", sorted(FOLLOW_UPS))
async def test_follow_up_modifies_the_stored_plan(monkeypatch, case_id):
    message, raw, expect = FOLLOW_UPS[case_id]
    _planner(monkeypatch, raw)
    out = await agent.plan_node({"message": message, "last": _last(case_id), "turns": [{}]})
    plan = out["plan"]
    for k, v in expect.items():
        assert plan[k] == v, (k, plan[k])
    assert out["follow_up"]


async def test_follow_up_reuses_resolved_entities_without_re_resolving(monkeypatch):
    message, raw, _ = FOLLOW_UPS["followup_year"]
    _planner(monkeypatch, raw)
    last = _last("followup_year")
    planned = await agent.plan_node({"message": message, "last": last, "turns": [{}]})
    assert planned["reuse_places"] is True

    async def must_not_resolve(*a, **k):
        raise AssertionError("re-resolved a place the follow-up didn't change")

    monkeypatch.setattr(agent, "aresolve_place", must_not_resolve)
    routed = await agent.route_node({**planned, "message": message, "last": last})
    assert routed["places"] == [BRONX] and routed["route"] == "compiled"
    compiled = compile_plan(routed["plan"], routed["places"], CTX)
    assert isinstance(compiled, Compiled)
    assert {"Bronx", 2023} <= {v for v in compiled.params.values() if not isinstance(v, list)}
    assert ["Robbery"] in compiled.params.values()


async def test_follow_up_with_a_new_place_resolves_only_that_place(monkeypatch):
    message, raw, _ = FOLLOW_UPS["followup_place"]
    _planner(monkeypatch, raw)
    last = _last("followup_place")
    planned = await agent.plan_node({"message": message, "last": last, "turns": [{}]})
    assert planned["reuse_places"] is False
    resolved = []

    async def resolve(_read, name):
        resolved.append(name)
        return {"primary": BROOKLYN["primary"], "candidates": []}

    monkeypatch.setattr(agent, "aresolve_place", resolve)
    routed = await agent.route_node({**planned, "message": message, "last": last})
    assert resolved == ["Brooklyn"]
    compiled = compile_plan(routed["plan"], routed["places"], CTX)
    assert "Brooklyn" in compiled.params.values()
    assert ["Felony Assault"] in compiled.params.values()


async def test_a_new_question_is_not_merged_into_the_previous_plan(monkeypatch):
    raw = CASES["shootings_2024"][0]
    _planner(monkeypatch, raw)
    out = await agent.plan_node({"message": raw["standalone_question"],
                                 "last": _last("followup_type"), "turns": [{}]})
    assert not out["follow_up"] and out["plan"]["dataset"] == "shootings"
    assert out["plan"]["crime_types"] == []


async def test_three_turn_conversation_keeps_building_on_the_latest_plan(monkeypatch):
    last = _last("followup_type")  # burglaries, Queens, 2024
    _planner(monkeypatch, FOLLOW_UPS["followup_type"][1])
    t2 = await agent.plan_node({"message": "And how many robberies?", "last": last,
                                "turns": [{}]})
    last2 = {**last, "semantic": t2["plan"]}
    _planner(monkeypatch, {"intent": "data", "standalone_question": "What about 2022?"})
    t3 = await agent.plan_node({"message": "What about 2022?", "last": last2, "turns": [{}, {}]})
    assert t3["plan"]["crime_types"] == ["Robbery"]
    assert t3["plan"]["time_start"] == "2022-01-01" and t3["plan"]["places"] == ["Queens"]


async def test_unresolved_place_asks_instead_of_answering_for_fewer_places(monkeypatch):
    async def resolve(_read, name):
        return {"primary": QUEENS["primary"]} if name == "Queens" else {"primary": None}

    async def no_building(_name):
        return None

    monkeypatch.setattr(agent, "aresolve_place", resolve)
    monkeypatch.setattr(agent, "_locate_building", no_building)
    plan = {**CASES["followup_type"][0], "places": ["Queens", "Atlantis"]}
    out = await agent.route_node({"plan": plan, "context": CTX, "message": "x"})
    assert out["route"] == "clarify" and "Atlantis" in out["plan"]["clarification"]


# ── multi-area forecasts ──


@pytest.fixture
def forecasts(monkeypatch):
    async def coverage():
        cov = Coverage(dt.date(2026, 12, 1), dt.date(2026, 12, 31))
        return {"neighborhood": cov, "precinct": cov}

    async def total(area_, start, end):
        if area_ and area_["name"] == "Bronx":
            return ["date", "predicted_crimes"], [], False  # no rows for this one
        n = 10.0 if area_ is None else float(len(area_["name"]))
        return ["date", "predicted_crimes"], [{"date": str(start), "predicted_crimes": n}], False

    monkeypatch.setattr(agent.forecast, "total_coverage", coverage)
    monkeypatch.setattr(agent.forecast, "total_forecast", total)
    monkeypatch.setattr(agent, "today_ny", lambda: dt.date(2026, 12, 8))


async def test_multi_area_forecast_labels_every_row(forecasts):
    plan = {"intent": "forecast", "standalone_question": "Forecast for Brooklyn and the 75th",
            "time_start": "2026-12-09", "time_end": "2026-12-09"}
    out = await agent.forecast_analyst({"plan": plan, "places": [BROOKLYN, P75, MANHATTAN]})
    assert out["columns"][0] == "area"
    assert {r["area"] for r in out["rows"]} == {"Brooklyn", "75th Precinct", "Manhattan"}
    assert out["description"]["areas"] == ["Brooklyn", "75th Precinct", "Manhattan"]
    assert out["semantics"]["columns"]["low"]["kind"] == "non_additive"


async def test_forecast_says_which_areas_have_no_rows(forecasts):
    plan = {"intent": "forecast", "standalone_question": "x", "time_start": "2026-12-09",
            "time_end": "2026-12-09"}
    out = await agent.forecast_analyst({"plan": plan, "places": [BROOKLYN, BRONX]})
    assert any("Bronx" in c for c in out["caveats"])


async def test_forecast_for_too_many_areas_asks_for_clarification(forecasts):
    plan = {"intent": "forecast", "standalone_question": "x"}
    many = [area("precinct", n, f"{n}th Precinct") for n in range(70, 77)]
    out = await agent.forecast_analyst({"plan": plan, "places": many})
    assert out["outcome"] == "clarify" and out["plan"]["clarification"]


async def test_forecast_outside_coverage_is_clamped_or_refused(forecasts):
    plan = {"intent": "forecast", "standalone_question": "x", "time_start": "2026-12-25",
            "time_end": "2027-01-10"}
    out = await agent.forecast_analyst({"plan": plan, "places": []})
    assert any("2026-12-31" in c for c in out["caveats"])
    plan = {**plan, "time_start": "2027-03-01", "time_end": "2027-03-02"}
    out = await agent.forecast_analyst({"plan": plan, "places": []})
    # A fixed reply naming the available dates (no model call), never "no records" or zero.
    assert out["outcome"] == "unavailable" and "2026-12-31" in out["answer"]
    assert out["description"]["reason"] == "outside_forecast_horizon"


# ── validated answers ──


def _answer_state(**kw) -> dict:
    rows = [{"borough": "Brooklyn", "robberies": 4321}]
    base = {"message": "How many robberies in Brooklyn in 2024?",
            "plan": {"intent": "data", "standalone_question": "Robberies in Brooklyn in 2024",
                     "time_start": "2024-01-01", "time_end": "2024-12-31",
                     "crime_types": ["Robbery"], "wants_chart": "no"},
            "context": CTX, "route": "compiled", "places": [BROOKLYN], "language": "sql",
            "query": "SELECT \"BOROUGH\" AS borough, count(*) AS robberies FROM crime_incidents "
                     "WHERE \"BOROUGH\" = 'Brooklyn' AND \"YEAR\" = 2024 GROUP BY 1",
            "columns": ["borough", "robberies"], "rows": rows,
            "outcome": "answered", "turns": []}
    return base | kw


def _claims_for(user: str, value: int) -> list[dict]:
    """What a well-behaved model returns: a claim pointing at the cell it quotes."""
    qid = re.search(r'"query_id": "(q_[0-9a-f]{10})"', user).group(1)
    return [{"claim_type": "metric_value", "metric": "robberies", "value": value,
             "unit": "robberies", "dimensions": {"borough": "Brooklyn"},
             "evidence": {"query_id": qid, "row_id": "r0", "column": "robberies"}}]


def _writer(monkeypatch, texts: list[str]):
    calls = []

    async def write(system, user):
        calls.append(user)
        text = texts[len(calls) - 1]
        return text, {"claims": _claims_for(user, 4321) if "4,321" in text else []}, []

    monkeypatch.setattr(agent, "_write", write)
    return calls


async def test_valid_answer_passes_first_time(monkeypatch):
    calls = _writer(monkeypatch, ["There were 4,321 robberies in Brooklyn in 2024."])
    out = await agent.answer(_answer_state())
    assert out["validation"]["status"] == "passed" and len(calls) == 1
    assert out["last"]["semantic"]["crime_types"] == ["Robbery"]
    assert out["last"]["places"][0]["primary"]["name"] == "Brooklyn"
    assert out["last"]["dataset_version"] == CTX["dataset_version"] and out["last"]["result_ref"]


async def test_invalid_answer_is_regenerated_once(monkeypatch):
    calls = _writer(monkeypatch, ["Brooklyn is the safest borough with 5,000 robberies.",
                                  "There were 4,321 robberies in Brooklyn in 2024."])
    out = await agent.answer(_answer_state())
    assert out["validation"]["status"] == "regenerated" and len(calls) == 2
    assert "REJECTED" in calls[1]
    assert out["answer"].startswith("There were 4,321")


async def test_twice_invalid_answer_falls_back_to_data_only(monkeypatch):
    calls = _writer(monkeypatch, ["Brooklyn is dangerous.", "It had 9,999 robberies."])
    out = await agent.answer(_answer_state())
    assert out["validation"]["status"] == "data_only" and len(calls) == 2
    assert "4,321" in out["answer"] and "dangerous" not in out["answer"]


async def test_clarification_needs_no_model_call(monkeypatch):
    calls = _writer(monkeypatch, [])
    state = _answer_state(route="clarify", rows=[], columns=[], outcome="",
                          plan={**_answer_state()["plan"],
                                "clarification": "Which Jamaica do you mean?"})
    out = await agent.answer(state)
    assert out["outcome"] == "clarify" and out["answer"] == "Which Jamaica do you mean?"
    assert calls == []


# ── stale graph ──


async def test_stale_graph_answers_carry_a_caveat(monkeypatch):
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, max_query_attempts=3))

    async def invoke(_model, _messages):
        return SimpleNamespace(content="MATCH (n:Precinct) RETURN count(n) AS precincts")

    async def read(_q):
        return [{"precincts": 77}]

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(agent, "read_cypher", read)
    state = {"plan": {"standalone_question": "Precincts adjacent to the 75th"},
             "places": [], "unresolved_places": [], "turns": []}
    stale = {**CTX, "graph_through": "2026-10-31", "graph_stale": True}
    out = await agent.graph_analyst({**state, "context": stale})
    assert any("2026-10-31" in c and "2026-11-27" in c for c in out["caveats"])
    fresh = await agent.graph_analyst({**state, "context": CTX})
    assert fresh["caveats"] == []
