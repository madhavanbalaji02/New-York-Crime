"""A turn that does not commit leaves the persisted conversation byte-for-byte unchanged.

The real graph runs on the real LangGraph AsyncPostgresSaver, through the real api._run_turn,
connection pool, thread table and answer cache, in a fresh database that is dropped
afterwards. Only the model provider, place lookup and forecast tables are fakes (synthetic
rows; no network, no Groq).

Every row of every table the chat service persists (checkpoints, checkpoint_blobs,
checkpoint_writes, chat_threads, chat_cache) is compared as text, bytea included, before and
after each failure: the user's message, its plan, slots, places, a pending request, the
message history and the thread's last_seen must not change. The error event sent to the page
is allowed; the failed turn itself is not stored.

Run with RAG_TEST_PG_DSN=postgresql://postgres:...@localhost:5432/postgres (CI sets it)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import uuid
from types import SimpleNamespace

import groq
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from test_explicit_forecast import (
    COMPOUND,
    FALLBACK,
    MAIN,
    SIMPLE,
    TODAY,
    provider_error,
    real_models,
    schema_failure,
)
from test_quant_forecast_conversations import QuantChat

from nyc_crime_rag import agent, answer_cache, api, llm, observability, resolve
from nyc_crime_rag.concurrency import Channel

DSN = os.environ.get("RAG_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")

TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations",
          "chat_threads", "chat_cache")
ANSWERED, PENDING, FRESH = "thread-answered", "thread-pending", "thread-fresh"
# A new question the planner model must plan (historical, so never an explicit forecast).
NEW_QUESTION = "How have robberies in Brooklyn changed since 2020?"
BROOKLYN_FORECAST = {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]}
COMMITTED = (*agent.COMMIT_OUTCOMES,)


def rate_limit():
    exc = provider_error(groq.RateLimitError, 429, "rate_limit_exceeded")
    exc.response.headers["retry-after"] = "900"
    return exc


class Recorder:
    """The page's side of a turn: every event sent."""

    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, item):
        self.sent.append(item)

    async def finish(self):
        pass


class Guard:
    @contextlib.asynccontextmanager
    async def hold(self, _thread):
        yield

    @contextlib.asynccontextmanager
    async def slot(self, timeout=None, reservation=None):
        yield


class Observation:
    def update(self, **_kw):
        pass


class Langfuse:
    @contextlib.contextmanager
    def start_as_current_observation(self, **_kw):
        yield Observation()

    def get_current_trace_id(self):
        return None


@contextlib.asynccontextmanager
async def live_service(chat, monkeypatch):
    """A fresh database with the service's own tables, and app_state pointing at it."""
    import psycopg
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    name = f"turnstate_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(DSN, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    dsn = DSN.rsplit("/", 1)[0] + f"/{name}"
    pool = AsyncConnectionPool(dsn, min_size=1, max_size=4, open=False, kwargs={
        "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    try:
        await pool.open(wait=True, timeout=15)
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        async with pool.connection() as conn:  # the API's own DDL (api.lifespan)
            await conn.execute("""CREATE TABLE IF NOT EXISTS chat_threads (
                                    thread_id text PRIMARY KEY,
                                    last_seen timestamptz NOT NULL DEFAULT now())""")
            await conn.execute(answer_cache.TABLE_DDL)
        chat.graph = agent.build_graph(saver)
        monkeypatch.setattr(api, "app_state", {"graph": chat.graph, "saver": saver,
                                               "cp_pool": pool, "threads": Guard(),
                                               "capacity": Guard()})
        monkeypatch.setattr(api, "settings", lambda: SimpleNamespace(slot_wait_s=1.0,
                                                                     groq_model=MAIN))
        monkeypatch.setattr(api, "get_client", lambda: Langfuse())
        monkeypatch.setattr(api, "propagate_attributes",
                            lambda **_k: contextlib.nullcontext())
        monkeypatch.setattr(api, "CallbackHandler", BaseCallbackHandler)
        yield pool
    finally:
        await pool.close()
        with psycopg.connect(DSN, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


async def snapshot(pool) -> dict[str, list[str]]:
    """Every row of every persisted table, as PostgreSQL's text form (bytea as hex)."""
    out = {}
    async with pool.connection() as conn:
        for table in TABLES:
            cur = await conn.execute(f"SELECT t::text AS r FROM {table} t ORDER BY 1")
            out[table] = [r["r"] for r in await cur.fetchall()]
    return out


async def run(message: str, thread: str, channel=None) -> list[dict]:
    """One question through api._run_turn; the events the page was sent."""
    observability.current.set(observability.TurnMetrics())
    channel = channel or Recorder()
    req = api.ChatRequest(message=message, thread_id=thread)
    await api._run_turn(req, message, channel)
    return getattr(channel, "sent", [])


async def committed_baseline(chat, monkeypatch, pool) -> dict[str, list[str]]:
    """Three conversations: an answered forecast, a pending forecast request, and none; plus
    a cached answer."""
    real_models(monkeypatch, {})
    sent = await run(COMPOUND, ANSWERED)
    assert sent[-1]["data"]["outcome"] == "answered"
    real_models(monkeypatch, {}, plan={"standalone_question": "Forecast robberies",
                                       "intent": "forecast", "crime_types": ["Robbery"]})
    sent = await run("Forecast robberies", PENDING)
    assert sent[-1]["data"]["outcome"] == "clarify"
    pending = (await chat.graph.aget_state({"configurable": {"thread_id": PENDING}})).values
    assert pending["forecast_slots"].get("status") == "pending"
    await answer_cache.put_answer(pool, "a cached question", "v", MAIN, "h",
                                  [{"event": "token", "data": "x"}], {"question": "q"}, {})
    before = await snapshot(pool)
    assert before["checkpoints"] and before["chat_threads"] and before["chat_cache"]
    return before


async def planner_waits_forever(monkeypatch) -> asyncio.Event:
    started = asyncio.Event()

    class Runnable:
        async def ainvoke(self, messages, config=None):
            started.set()
            await asyncio.Event().wait()

    real_models(monkeypatch, {})
    monkeypatch.setattr(llm.Model, "build", lambda self, name: Runnable())
    return started


@pytest.fixture
def chat(monkeypatch):
    c = QuantChat(monkeypatch)
    monkeypatch.setattr(agent, "today_ny", lambda: TODAY)
    monkeypatch.setattr(resolve, "today_nyc", lambda: TODAY)
    return c


FAILURES = {
    # every model's structured output refused: planning_error
    "structured_output": ({MAIN: schema_failure, FALLBACK: schema_failure}, "planning_error"),
    # every model rate limited past the wait: rate_limited
    "rate_limit": ({MAIN: rate_limit, FALLBACK: rate_limit}, "rate_limited"),
    # an unexpected planner exception: not retried, the generic error
    "planner_exception": ({MAIN: lambda: RuntimeError("boom")}, "error"),
}


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize("thread", [ANSWERED, PENDING, FRESH])
@pytest.mark.asyncio
async def test_a_failed_planning_turn_changes_no_persisted_row(chat, monkeypatch, failure,
                                                                thread):
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        behaviour, outcome = FAILURES[failure]
        calls = real_models(monkeypatch, behaviour)
        sent = await run(NEW_QUESTION, thread)
        assert calls  # the planner model was reached
        assert [e["event"] for e in sent][-2:] == ["error", "done"]
        assert sent[-1]["data"]["outcome"] == outcome
        assert await snapshot(pool) == before


@pytest.mark.parametrize("thread", [ANSWERED, PENDING, FRESH])
@pytest.mark.asyncio
async def test_a_failure_after_planning_changes_no_persisted_row(chat, monkeypatch, thread):
    """Planned, then the forecast query raises: the plan, places and slots of the turn are
    not kept."""
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        real_models(monkeypatch, {}, plan={"standalone_question": NEW_QUESTION,
                                           **BROOKLYN_FORECAST})

        async def broken(*_a, **_k):
            raise RuntimeError("the forecast table is unavailable")
        monkeypatch.setattr(agent.forecast, "crime_type_forecast", broken)
        sent = await run("Forecast robberies in Brooklyn next week", thread)
        assert sent[-1]["event"] == "done"
        assert sent[-1]["data"]["outcome"] not in COMMITTED
        assert await snapshot(pool) == before


@pytest.mark.parametrize("thread", [ANSWERED, PENDING, FRESH])
@pytest.mark.asyncio
async def test_a_cancelled_turn_changes_no_persisted_row(chat, monkeypatch, thread):
    """Cancelled while the planner is waiting (a shutdown past its grace period)."""
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        started = await planner_waits_forever(monkeypatch)
        task = asyncio.create_task(run(NEW_QUESTION, thread))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await snapshot(pool) == before


@pytest.mark.parametrize("thread", [ANSWERED, PENDING, FRESH])
@pytest.mark.asyncio
async def test_a_failed_turn_after_the_client_disconnected_changes_no_persisted_row(
        chat, monkeypatch, thread):
    """The page is gone (its channel closed: events are discarded); the turn still runs to
    its end, and as it fails nothing of it is stored."""
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        real_models(monkeypatch, {MAIN: schema_failure, FALLBACK: schema_failure})
        channel = Channel(maxsize=8)
        channel.close()
        observability.current.set(observability.TurnMetrics())
        req = api.ChatRequest(message=NEW_QUESTION, thread_id=thread)
        await api._run_turn(req, NEW_QUESTION, channel)
        assert await snapshot(pool) == before


@pytest.mark.asyncio
async def test_the_committed_state_is_usable_after_every_failure(chat, monkeypatch):
    """After all the failures, the answered forecast's follow-up and the pending request's
    slot reply both work from the state committed before them."""
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        for behaviour, _ in FAILURES.values():
            real_models(monkeypatch, behaviour)
            await run(NEW_QUESTION, ANSWERED)
            await run(NEW_QUESTION, PENDING)
        assert await snapshot(pool) == before
        calls = real_models(monkeypatch, {})
        sent = await run("Using those seven point forecasts, calculate their total.", ANSWERED)
        assert sent[-1]["data"]["outcome"] == "answered" and calls == []
        sent = await run("75th Precinct, December 20 to December 26, 2026", PENDING)
        assert sent[-1]["data"]["outcome"] == "answered" and calls == []
        assert sent[-1]["data"]["route"] == "forecast"


@pytest.mark.asyncio
async def test_a_committed_turn_is_stored(chat, monkeypatch):
    """The other side: an answered turn is checkpointed, its history grows and its thread is
    touched."""
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        real_models(monkeypatch, {})
        sent = await run("Using those seven point forecasts, calculate their total.", ANSWERED)
        assert sent[-1]["data"]["outcome"] == "answered"
        after = await snapshot(pool)
        assert len(after["checkpoints"]) > len(before["checkpoints"])
        assert after["chat_threads"] != before["chat_threads"]
        state = (await chat.graph.aget_state({"configurable": {"thread_id": ANSWERED}})).values
        assert len(state["turns"]) == 2


TOTAL_TURNS = [
    (f"{SIMPLE} Calculate the seven-day total and daily mean.", None),
    ("What is the total?", None),
    # the planner drops the crime type; it is restored, then the turn fails
    ("Forecast robbery for the 75th Precinct next week with the seven-day total",
     {"standalone_question": "q", "intent": "forecast", "places": ["75th Precinct"]}),
]


@pytest.mark.parametrize("ending", ["query_fails", "cancelled"])
@pytest.mark.parametrize("message,plan", TOTAL_TURNS)
@pytest.mark.asyncio
async def test_a_failed_or_cancelled_total_turn_changes_no_persisted_row(
        chat, monkeypatch, message, plan, ending):
    async with live_service(chat, monkeypatch) as pool:
        before = await committed_baseline(chat, monkeypatch, pool)
        real_models(monkeypatch, {}, plan=plan)
        started = asyncio.Event()

        async def query(_area, types, *_a):
            assert tuple(types) == ("Robbery",)
            started.set()
            if ending == "query_fails":
                raise RuntimeError("the forecast table is unavailable")
            await asyncio.Event().wait()
        monkeypatch.setattr(agent.forecast, "crime_type_forecast", query)
        task = asyncio.create_task(run(message, ANSWERED))
        await asyncio.wait_for(started.wait(), 10)
        if ending == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task)[-1]["data"]["outcome"] not in COMMITTED
        assert await snapshot(pool) == before
