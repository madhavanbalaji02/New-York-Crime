"""The real chat API with its model, graph and databases replaced by fakes, for load tests.

    cd rag && uv run uvicorn loadtest.harness:app --host 127.0.0.1 --port 8765 \
        --timeout-graceful-shutdown 20

Everything between the HTTP request and the agent is the production code path of
nyc_crime_rag.api: validation, the per-conversation locks, the capacity limiter and its
queue, 503/429 with Retry-After, the SSE channel and heartbeats, the background turn tasks,
the validated-answer cache replay and the graceful-shutdown drain. Only these are replaced:

  * the LangGraph agent -> FakeGraph: streams an answer at a configurable model speed
    (LOADTEST_MODEL_MS per answer) and keeps per-conversation memory. Markers in the message
    choose a failure: [slow] (10x slower), [429] (model rate limit), [model-timeout],
    [db-timeout] (the query times out; the turn ends with an apology, as in production);
  * the answer cache's table -> an in-memory dict (so cache hits can be measured);
  * Postgres/Neo4j/embedding health checks -> a switch (POST /loadtest/ready);
  * Langfuse tracing is disabled.

Every answer quotes the previous question *of its own conversation*, so a load test can detect
cross-conversation leakage. Never deploy this: it binds to localhost and is not in any image.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from types import SimpleNamespace

os.environ.setdefault("GROQ_API_KEY", "loadtest-placeholder-not-a-key")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "")
# Never connected to: the harness replaces every database call.
os.environ.setdefault("AGENT_PG_USER", "loadtest")
os.environ.setdefault("AGENT_PG_PASSWORD", "loadtest-placeholder")
os.environ.setdefault("CHECKPOINT_POSTGRES_URI", "postgresql://unused@127.0.0.1:1/unused")

from fastapi import Body
from langfuse import Langfuse

from nyc_crime_rag import agent, answer_cache, api, llm
from nyc_crime_rag.concurrency import Capacity, Channel, TaskRegistry, ThreadLocks
from nyc_crime_rag.config import settings

MODEL_MS = float(os.environ.get("LOADTEST_MODEL_MS", "600"))
TOKENS = 12
CTX = {"today": "2026-12-08", "data_through": "2026-11-27", "data_through_year": 2026,
       "latest_full_year": 2025, "window_start": "2021-01-01", "graph_ok": True,
       "graph_through": "2026-11-27", "graph_stale": False,
       "dataset_version": "pg:2026-11-27;graph:2026-11-27"}
STATE = {"ready": True}
STATS = defaultdict(int)


class CountingChannel(Channel):
    """api.Channel that counts open SSE streams (created and not yet closed)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        STATS["streams_opened"] += 1
        self._counted = True

    def close(self) -> None:
        if getattr(self, "_counted", False):
            STATS["streams_closed"] += 1
            self._counted = False
        super().close()


class FakeGraph:
    def __init__(self) -> None:
        self.threads: dict[str, list[dict]] = defaultdict(list)

    @staticmethod
    def _tid(config: dict) -> str:
        return config["configurable"]["thread_id"]

    async def aget_state(self, config):
        return SimpleNamespace(values={"turns": list(self.threads[self._tid(config)])})

    async def aupdate_state(self, config, values, as_node=None):
        self.threads[self._tid(config)] += values.get("turns", [])

    async def astream(self, inp, config, stream_mode=None):
        STATS["turns_started"] += 1
        try:
            async for item in self._turn(inp, config):
                yield item
        finally:  # answered, failed or cancelled: the turn is accounted for
            STATS["turns_ended"] += 1

    async def _turn(self, inp, config):
        tid, msg = self._tid(config), inp["message"]
        previous = self.threads[tid]
        yield "custom", {"event": "status", "data": {"step": "planning"}}
        per_token = MODEL_MS / 1000 / TOKENS * (10 if "[slow]" in msg else 1)
        if "[429]" in msg:
            await asyncio.sleep(per_token)
            raise llm.RateLimited("rate limited", retry_after=30)
        if "[model-timeout]" in msg:
            await asyncio.sleep(per_token * 2)
            raise TimeoutError("model call timed out")
        yield "custom", {"event": "status", "data": {"step": "querying_sql"}}
        if "[db-timeout]" in msg:
            await asyncio.sleep(per_token * 2)
            text, outcome, validation = ("Sorry, that query took too long. Try a shorter "
                                         "period or one area."), "query_error", "not_needed"
        else:
            yield "custom", {"event": "table", "data": {
                "columns": ["borough", "complaints"],
                "rows": [{"borough": "Brooklyn", "complaints": 1245}], "truncated": False}}
            text = f"Answer to [{msg}]."
            if previous:
                text += f" Previous question in this conversation: [{previous[-1]['question']}]."
            outcome, validation = "answered", "passed"
        size = max(1, len(text) // TOKENS)
        for i in range(0, len(text), size):
            await asyncio.sleep(per_token)
            yield "custom", {"event": "token", "data": text[i:i + size]}
        turn = {"question": msg, "standalone_question": msg, "route": "compiled",
                "answer": text[:600]}
        self.threads[tid].append(turn)
        STATS["turns_finished"] += 1
        yield "values", {"outcome": outcome, "route": "compiled",
                         "validation": {"status": validation}, "turns": self.threads[tid][-5:],
                         "plan": {"standalone_question": msg}, "places": [], "last": {},
                         "context": CTX, "answer": text}


_CACHE: dict = {}


async def get_answer(_pool, question, dataset_version, model):
    hit = _CACHE.get((question, dataset_version, model))
    STATS["cache_hits" if hit else "cache_misses"] += 1
    return hit


async def put_answer(_pool, question, dataset_version, model, _phash, events, turn, last):
    _CACHE[(question, dataset_version, model)] = (answer_cache.compact(events),
                                                  answer_cache.scrub_turn(turn), last)


async def data_context():
    return CTX


async def checks():
    ok = STATE["ready"]
    return {"postgres": ok, "memory": ok, "graph": True, "embeddings": True}


@asynccontextmanager
async def lifespan(_app):
    s = settings()
    Langfuse(tracing_enabled=False)
    tasks = TaskRegistry()
    api.app_state.update(
        graph=FakeGraph(), saver=None, cp_pool=None, tasks=tasks,
        capacity=Capacity(s.max_active_turns, s.max_waiting_turns, s.retry_after_s),
        threads=ThreadLocks(s.max_pending_per_thread), draining=False)
    try:
        yield
    finally:
        # The production drain: refuse new questions, let running turns finish.
        api.app_state["draining"] = True
        started = time.monotonic()
        await tasks.shutdown(s.shutdown_grace_s)
        print(f"harness: drained in {time.monotonic() - started:.2f}s, "
              f"turns started {STATS['turns_started']}, finished {STATS['turns_finished']}, "
              f"ended {STATS['turns_ended']}",
              flush=True)


agent.data_context = data_context
answer_cache.get_answer = get_answer
answer_cache.put_answer = put_answer
api._checks = checks
api.Channel = CountingChannel
app = api.app
app.router.lifespan_context = lifespan


@app.get("/loadtest/stats")
async def stats():
    cap = api.app_state["capacity"].snapshot() if "capacity" in api.app_state else {}
    return {"pid": os.getpid(), "capacity": cap, "tasks": len(api.app_state.get("tasks") or []),
            "open_streams": STATS["streams_opened"] - STATS["streams_closed"], **STATS,
            "model_ms": MODEL_MS, "draining": api.app_state.get("draining")}


@app.post("/loadtest/ready")
async def set_ready(ok: bool = Body(embed=True)):
    STATE["ready"] = ok
    return {"ready": ok}
