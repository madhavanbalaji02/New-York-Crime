"""One conversation through the real agent: real planning checks, compiler, SQL on the made-up
database, evidence, validation and the final gate. Scripted: the planner's reply, the written
answer, the name lookup and the border map. No model is called."""

from __future__ import annotations

import asyncio
import contextlib
import re
from types import SimpleNamespace

from contract import world
from langgraph.checkpoint.memory import MemorySaver

from nyc_crime_rag import agent, prompts
from nyc_crime_rag.knowledge.lookup import direct_reference
from nyc_crime_rag.tools import places as place_tools
from nyc_crime_rag.tools import postgres

KIND = {"Precinct": "precinct", "Borough": "borough", "CouncilDistrict": "council_district",
        "Neighborhood": "neighborhood"}


def place(kind: str, v) -> dict:
    m = {"area_type": kind, "label": next(k for k, x in KIND.items() if x == kind), "id": v,
         "name": world.name(kind, v), "score": 1.0, "profile_id": f"{kind}:{v}"}
    return {"primary": m, "candidates": [m]}


def lookup(text: str) -> dict:
    d = direct_reference(text) or direct_reference(re.sub(r"^(\d+(?:st|nd|rd|th))$", r"\1 precinct", text)) \
        or direct_reference(re.sub(r"\bprecincts$", "precinct", text))
    if d:
        kind, v = KIND[d[0]], next(iter(d[2].values()))
        known = kind == "borough" or (kind == "precinct" and v in world.BORO_OF) or v in world.DISTRICT_HOME or \
            v in world.HOODS
        return place(kind, v) if known else {"primary": None, "candidates": []}
    low = text.lower().strip()
    if low == "midtown south precinct":
        return place("precinct", 14)
    if low == "astoria":
        return place("neighborhood", "QN0103")
    hit = [c for c, n in world.HOODS.items() if n.lower() == low] or [
        c for c, n in world.HOODS.items() if low and low in n.lower()]
    return place("neighborhood", hit[0]) if hit else {"primary": None, "candidates": []}


def unwritable(_user: str) -> str:
    """A written answer that fails validation, so the turn ends in the data-only answer."""
    return "There were 987,654,321 of them.\n" + prompts.META_MARKER + '\n{"claims": [], "chart": null}'


class _Conn:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return None


def converse(cur, turns, writer=None, patch=None, graph_down=None) -> list[SimpleNamespace]:
    """turns: [(message, planner reply)], or ("", {"filters": ...}) for changed filters. `cur` is a cursor on the made-up database.

    Answers with figures are written by code, as in production. With a `writer`, the code-written
    answer is switched off and the writer's text goes through the validator instead: that is how the
    second line of defence, which every code-written answer also passes, is tested on wrong text."""
    if writer is not None:
        patch = [(agent, "_code_built_data", lambda *_a: None), *(patch or [])]
    writer = writer or unwritable
    sent, now, out = [], {}, []

    async def fetch(_conn, sql, params=None, max_rows=None):
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        rows = [{c: postgres.jsonable(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()]
        return cols, rows[:1000], len(rows) > 1000

    async def ctx():
        return dict(world.CTX)

    async def nothing(*_a, **_k):
        return {"examples": [], "glossary": [], "profiles": []}

    async def none(*_a, **_k):
        return None

    async def resolve_place(_run, text):
        return lookup(text)

    async def graph(query, params=None):
        assert "ADJACENT_TO" in query, "only the fixed border query may run"
        if graph_down:
            raise graph_down
        kind = KIND[re.search(r"\(:(\w+)", query)[1]]
        return [{"id": v, "name": world.name(kind, v)} for v in world.BORDERS.get((kind, params["id"]), [])]

    class Model:
        def __init__(self, plan=False):
            self.plan = plan

        def with_structured_output(self, *_a, **_k):
            return Model(True)

    async def invoke(model, _messages):
        assert model.plan, "a model was asked for something other than a plan"
        assert "filters" not in now["plan"], "a model was asked about filters"
        return agent.Plan(**({"places": [], "crime_types": [], "intent": "data",
                              "standalone_question": now["message"]} | now["plan"]))

    async def stream(_model, messages):
        yield writer(messages[-1].content)

    config = SimpleNamespace(history_turns=5, max_result_rows=1000, llm_rows=30,
                             pg_analytics_db="analytics", answer_diagnostics=False)
    changes = [(agent, "settings", lambda: config), (agent, "emit", lambda k, d: sent.append((k, d))), (agent, "data_context", ctx),
               (agent, "_retrieve", nothing), (agent, "aresolve_place", resolve_place), (agent, "read_cypher", graph),
               (place_tools, "geocode", none), (agent.answer_cache, "get_result", none),
               (agent.answer_cache, "put_result", none), (agent.postgres, "fetch", fetch),
               (agent.postgres, "connection", lambda *_a: _Conn()), (agent.llm, "chat_model", lambda *_a, **_k: Model()),
               (agent.llm, "invoke", invoke), (agent.llm, "stream_text", stream),
               (agent.resolve, "today_nyc", lambda: world.TODAY), *(patch or [])]
    with contextlib.ExitStack() as stack:
        for target, name, value in changes:
            old = getattr(target, name)
            setattr(target, name, value)
            stack.callback(setattr, target, name, old)

        async def run():
            g = agent.build_graph(MemorySaver())
            for message, plan in turns:
                now.update(message=message, plan=plan)
                sent.clear()
                f = await g.ainvoke({"message": message, "filters": plan.get("filters")}, {"configurable": {"thread_id": "t"}, "recursion_limit": 25})
                out.append(SimpleNamespace(
                    answer=f["answer"], outcome=f["outcome"], route=f.get("route"),
                    status=(f.get("validation") or {}).get("status"),
                    problems=(f.get("validation") or {}).get("problems"),
                    table=next((d for k, d in sent if k == "table"), None),
                    query=next((d["text"] for k, d in sent if k == "query"), None), final=f, sent=list(sent)))

        asyncio.run(run())
    return out
