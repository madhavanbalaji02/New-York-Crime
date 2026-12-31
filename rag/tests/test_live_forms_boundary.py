"""The 38 forms a real planner filled in during the live check of December 31, 2026, taken through the
response boundary. A form carries the model's own words (its rewrite of the question and its reason);
neither may reach the page, whatever the turn ends in. No model and no database."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from plans import CTX

from nyc_crime_rag import agent, api, response

FORMS = json.loads((Path(__file__).parent / "contract" / "live_forms.json").read_text())
TURNS = [(f"{i}.{n}", q, f) for i, ts in FORMS for n, (q, f) in enumerate(ts, 1) if f]
MARK = "zorvex heliotrope reasoning"  # stands for anything the model wrote for itself


def _area(name: str) -> dict:
    kind = "precinct" if "Precinct" in name else "council_district" if "District" in name else "borough"
    n = "".join(ch for ch in name if ch.isdigit())
    m = {"area_type": kind, "label": kind, "id": int(n) if n else name, "name": name, "score": 1.0, "profile_id": f"{kind}:{name}"}
    return {"primary": m, "candidates": [m]}


def _turn(monkeypatch, message: str, form: dict, draft: str) -> tuple[dict, str]:
    """(the turn, everything a visitor receives). `draft`: what a model writes, if one is asked to."""
    sent: list[tuple[str, object]] = []

    async def ctx():
        return dict(CTX)

    async def invoke(_model, _messages):
        return agent.Plan(**{**form, "reason": MARK, "standalone_question": f"{form['standalone_question']} ({MARK})"})

    async def resolve(_run, name):
        return _area(name)

    async def fetch(_conn, sql, params=None, max_rows=None):
        return ["complaints"], [{"complaints": 4321}], False

    async def nothing(*_a, **_k):
        return None

    async def empty(*_a, **_k):
        return {"examples": [], "glossary": [], "profiles": []}

    async def write(_system, _user):
        return draft, {"claims": [], "chart": None}, []

    class Conn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

    class Model:
        def with_structured_output(self, *_a, **_k):
            return self

    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics", answer_diagnostics=False))
    for target, name, value in (
            (agent, "emit", lambda k, d: sent.append((k, d))), (agent, "data_context", ctx), (agent, "aresolve_place", resolve), (agent, "_retrieve", empty),
            (agent, "_write", write), (agent.llm, "invoke", invoke), (agent.llm, "chat_model", lambda *_a, **_k: Model()),
            (agent.postgres, "fetch", fetch), (agent.postgres, "connection", lambda *_a: Conn()),
            (agent.answer_cache, "get_result", nothing), (agent.answer_cache, "put_result", nothing)):
        monkeypatch.setattr(target, name, value)

    async def run():
        state = {"message": message, "turns": []}
        state |= await agent.plan_node(state)
        state |= await agent.route_node(state)
        if state["route"] == "compiled":
            state |= await agent.compiled_analyst(state)
        elif state["route"] not in ("clarify", "none"):
            state |= {"outcome": "query_error", "error": MARK, "rows": [], "columns": []}  # a border map that is down
        return state | await agent.answer(state)

    out = asyncio.run(run())
    return out, "".join(api._sse(k, d) for k, d in sent)


@pytest.mark.parametrize("name,message,form", TURNS, ids=lambda x: x if isinstance(x, str) and len(x) < 7 else "")
def test_the_models_own_words_stay_inside(monkeypatch, name, message, form):
    out, page = _turn(monkeypatch, message, form, f"There were 4,321 of them ({MARK}).")
    assert out["answer"] and MARK not in out["answer"] and MARK not in page and "zorvex" not in page
    assert response.leak(out["answer"]) is None
    assert "No records matched" not in out["answer"]


def test_all_38_forms_are_here():
    assert len(TURNS) == 38


def test_the_check_notices_a_boundary_that_is_open(monkeypatch):
    """The same check on a deliberately broken boundary: the model's reason is appended to the reply."""
    name, message, form = TURNS[0]
    real = agent.answer

    async def leaky(state):
        out = await real(state)
        agent.emit("token", MARK)
        return {**out, "answer": out["answer"] + MARK}

    monkeypatch.setattr(agent, "answer", leaky)
    with pytest.raises(AssertionError):
        test_the_models_own_words_stay_inside(monkeypatch, name, message, form)
