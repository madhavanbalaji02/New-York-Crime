"""The whole LangGraph, two turns, with the model, database and retrieval replaced by fakes:
checks the node wiring, the state keys each node returns and that a follow-up reads the
previous turn's structured plan from the checkpoint."""

import contextlib
import re
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver
from plans import BRONX, CTX

from nyc_crime_rag import agent

pytestmark = pytest.mark.asyncio


@pytest.mark.usefixtures("model_writes")
async def test_two_turns_through_the_graph(monkeypatch):
    plans = iter([
        agent.Plan(intent="data", standalone_question="How many robberies in the Bronx in 2024?",
                   places=["Bronx"], crime_types=["Robbery"], time_start="2024-01-01",
                   time_end="2024-12-31"),
        agent.Plan(intent="data", standalone_question="What about 2023?", time_start="2023-01-01",
                   time_end="2023-12-31"),
    ])
    executed: list[dict] = []
    answers = iter(["There were 4,321 robberies in the Bronx in 2024.",
                    "There were 4,000 robberies in the Bronx in 2023."])

    async def invoke(_model, _messages):
        return next(plans)

    async def ctx():
        return CTX

    async def resolve(_read, name):
        assert name == "Bronx"
        return {"primary": BRONX["primary"], "candidates": []}

    @contextlib.asynccontextmanager
    async def connection(_db=None):
        yield None

    async def fetch(_conn, sql, params=None, max_rows=None):
        executed.append(params)
        year = 2023 if 2023 in params.values() else 2024
        return ["complaints"], [{"complaints": 4000 if year == 2023 else 4321}], False

    async def write(_system, user):
        text = next(answers)
        qid = re.search(r'"query_id": "(q_[0-9a-f]{10})"', user).group(1)
        value = int(re.search(r"(\d,\d{3})", text).group(1).replace(",", ""))
        claim = {"claim_type": "metric_value", "metric": "complaints", "value": value,
                 "unit": "complaints", "dimensions": {"borough": "Bronx"},
                 "evidence": {"query_id": qid, "row_id": "r0", "column": "complaints"}}
        return text, {"claims": [claim]}, []

    async def no_retrieval(*a, **k):
        return {"examples": [], "glossary": [], "profiles": []}

    async def no_cache(*a, **k):
        return None

    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
        with_structured_output=lambda *a, **k: None))
    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "aresolve_place", resolve)
    monkeypatch.setattr(agent.postgres, "connection", connection)
    monkeypatch.setattr(agent.postgres, "fetch", fetch)
    monkeypatch.setattr(agent, "_write", write)
    monkeypatch.setattr(agent, "_retrieve", no_retrieval)
    monkeypatch.setattr(agent.answer_cache, "get_result", no_cache)
    monkeypatch.setattr(agent.answer_cache, "put_result", no_cache)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics",
        max_query_attempts=3))

    graph = agent.build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t-e2e-1234"}}
    events: list[dict] = []
    async for mode, chunk in graph.astream({"message": "How many robberies in the Bronx in 2024?"},
                                           config, stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(chunk)
        else:
            first = chunk
    assert first["route"] == "compiled" and first["outcome"] == "answered"
    assert first["validation"]["status"] == "passed"
    kinds = [e["event"] for e in events]
    assert {"status", "table", "query", "token"} <= set(kinds)
    query = next(e["data"] for e in events if e["event"] == "query")
    assert query["source"] == "sql" and "Bronx" in query["text"]  # rendered for display only
    assert "".join(e["data"] for e in events if e["event"] == "token") == \
        "There were 4,321 robberies in the Bronx in 2024."
    assert first["last"]["semantic"]["crime_types"] == ["Robbery"]

    second = await graph.ainvoke({"message": "What about 2023?"}, config)
    assert second["follow_up"] == ["period"]
    assert second["places"][0]["primary"]["name"] == "Bronx"  # reused, not re-resolved
    assert 2023 in executed[-1].values() and ["Robbery"] in executed[-1].values()
    assert second["answer"].startswith("There were 4,000")
    assert len(second["turns"]) == 2
