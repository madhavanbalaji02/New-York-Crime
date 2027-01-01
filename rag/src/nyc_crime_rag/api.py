"""FastAPI app: SSE chat, feedback, health (DESIGN.md section 6). Served under /rag-api/.

Each question runs the LangGraph agent in a background task inside one Langfuse trace
("chat", session_id = thread_id, user_id = anonymous browser id), streaming custom events to
the client through a queue. Memory: LangGraph AsyncPostgresSaver in nyc_crime_chat; threads
idle for more than thread_ttl_hours are deleted by a background sweeper.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Literal

import groq
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.exceptions import OutputParserException
from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nyc_crime_rag import (
    agent,
    answer_cache,
    filters,
    llm,
    observability,
    resolve,
    response,
    safety,
    scope,
)
from nyc_crime_rag.concurrency import (
    Capacity,
    CapacityFull,
    Channel,
    Reservation,
    TaskRegistry,
    ThreadBusy,
    ThreadLocks,
)
from nyc_crime_rag.config import settings
from nyc_crime_rag.observability import TurnMetrics
from nyc_crime_rag.tools import forecast, postgres, retrieval
from nyc_crime_rag.tools.neo4j_mcp import graph_healthy

log = logging.getLogger("nyc_crime_rag")
PREFIX = "/rag-api"
_CLIENT_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")  # same rule as sql_chatbot's cleanClientId
_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

app_state: dict = {}


# ── lifespan ─────────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in ("httpx", "httpcore"):  # they log whole addresses, and a geocoder's holds what was typed
        logging.getLogger(name).setLevel(logging.WARNING)
    s = settings()
    Langfuse(tracing_enabled=bool(s.langfuse_public_key and s.langfuse_secret_key))
    await postgres.open_pools()
    cp_pool = AsyncConnectionPool(
        s.checkpoint_postgres_uri, min_size=1, max_size=8, open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    await cp_pool.open(wait=True, timeout=15)
    saver = AsyncPostgresSaver(cp_pool)
    await saver.setup()
    async with cp_pool.connection() as conn:
        await conn.execute("""CREATE TABLE IF NOT EXISTS chat_threads (
                                thread_id text PRIMARY KEY,
                                last_seen timestamptz NOT NULL DEFAULT now())""")
        await conn.execute(answer_cache.TABLE_DDL)
    answer_cache.set_pool(cp_pool)
    try:
        await retrieval.check_model()
    except Exception as exc:  # noqa: BLE001 - degrade (no retrieval), don't crash
        log.error("embedding model check failed: %s", type(exc).__name__)
    tasks = TaskRegistry()
    app_state.update(graph=agent.build_graph(saver), saver=saver, cp_pool=cp_pool, tasks=tasks,
                     capacity=Capacity(s.max_active_turns, s.max_waiting_turns,
                                       s.retry_after_s),
                     threads=ThreadLocks(s.max_pending_per_thread), draining=False)
    sweeper = tasks.spawn(_sweep_threads(), name="sweep-threads")
    try:
        yield
    finally:
        # Drain: refuse new questions, let running turns finish (their state is saved), then
        # stop the sweeper and close the pools.
        app_state["draining"] = True
        sweeper.cancel()
        await tasks.shutdown(s.shutdown_grace_s)
        answer_cache.set_pool(None)
        get_client().flush()
        await retrieval.close()
        await cp_pool.close()
        await postgres.close_pools()


app = FastAPI(title="NYC crime chatbot", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


async def _touch_thread(thread_id: str) -> None:
    async with app_state["cp_pool"].connection() as conn:
        await conn.execute(
            "INSERT INTO chat_threads (thread_id) VALUES (%s) "
            "ON CONFLICT (thread_id) DO UPDATE SET last_seen = now()", (thread_id,))


# LangGraph's checkpoint tables and the key of a row within one thread. The saver only ever
# inserts rows under new keys while a turn runs (a new checkpoint id, a new channel version, a
# new task id), so the rows a turn wrote are exactly the keys that were not there before it.
_CHECKPOINT_TABLES = (
    ("checkpoints", ("checkpoint_ns", "checkpoint_id")),
    ("checkpoint_blobs", ("checkpoint_ns", "channel", "version")),
    ("checkpoint_writes", ("checkpoint_ns", "checkpoint_id", "task_id", "idx")),
)


async def _checkpoint_keys(conn, thread_id: str) -> dict[str, set[tuple]]:
    keys: dict[str, set[tuple]] = {}
    for table, cols in _CHECKPOINT_TABLES:
        cur = await conn.execute(
            f"SELECT {', '.join(cols)} FROM {table} WHERE thread_id = %s", (thread_id,))
        keys[table] = {tuple(r.values()) if isinstance(r, dict) else tuple(r)
                       for r in await cur.fetchall()}
    return keys


async def _turn_start(thread_id: str) -> dict[str, set[tuple]] | None:
    """The thread's checkpoint rows before a turn runs (keys only). None only without the
    PostgreSQL checkpointer (unit tests on an in-memory graph): the service always has it."""
    if app_state.get("cp_pool") is None:
        return None
    async with app_state["cp_pool"].connection() as conn:
        return await _checkpoint_keys(conn, thread_id)


async def _forget_turn(thread_id: str, before: dict[str, set[tuple]]) -> None:
    """Delete every checkpoint row a turn wrote, in one transaction, so a turn that did not
    commit leaves the conversation exactly as it was: its message, plan, slots, places and the
    error LangGraph records for a failed step (which can carry an exception's text) are not
    kept. Rows that existed before the turn are not touched."""
    try:
        async with app_state["cp_pool"].connection() as conn, conn.transaction():
            for table, cols in _CHECKPOINT_TABLES:
                now = (await _checkpoint_keys(conn, thread_id))[table]
                added = sorted(now - before[table])
                if not added:
                    continue
                match = " AND ".join(f"{c} = %s" for c in cols)
                async with conn.cursor() as cur:
                    await cur.executemany(
                        f"DELETE FROM {table} WHERE thread_id = %s AND {match}",
                        [(thread_id, *key) for key in added])
    except Exception as exc:  # noqa: BLE001 - the turn has already failed; say so, no values
        log.error("failed turn could not be discarded: %s", type(exc).__name__)


async def _sweep_threads() -> None:
    """Delete conversations idle longer than the TTL (the server can't see tabs closing)."""
    s = settings()
    while True:
        try:
            async with app_state["cp_pool"].connection() as conn:
                cur = await conn.execute(
                    "SELECT thread_id FROM chat_threads "
                    "WHERE last_seen < now() - make_interval(hours => %s) LIMIT 500",
                    (s.thread_ttl_hours,))
                stale = [r["thread_id"] for r in await cur.fetchall()]
            for tid in stale:
                await app_state["saver"].adelete_thread(tid)
                async with app_state["cp_pool"].connection() as conn:
                    await conn.execute("DELETE FROM chat_threads WHERE thread_id = %s", (tid,))
            if stale:
                log.info("expired %d idle conversations", len(stale))
            await answer_cache.prune(app_state["cp_pool"])
        except Exception as exc:  # noqa: BLE001 - the next sweep tries again
            log.error("thread sweep failed: %s", type(exc).__name__)
        await asyncio.sleep(s.thread_sweep_interval_s)


# ── chat ─────────────────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str
    user_id: str | None = None


def _sse(event: str, data) -> str:
    """One event as sent. The only way onto the stream: whatever is handed in is rebuilt from its
    public fields (response.public_event), and what has none becomes an empty comment."""
    shown = response.public_event({"event": event, "data": data})
    if shown is None:
        log.error("an event was withheld from the stream")  # never its kind or content
        return ": withheld\n\n"
    return f"event: {shown['event']}\ndata: {json.dumps(shown['data'])}\n\n"


def _busy(status: int, retry_after: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message, "retry_after": retry_after}, status_code=status,
                        headers={"Retry-After": str(retry_after)})


async def _replay_cached(message: str, config: dict, channel: Channel, models: list[str],
                         ctx: dict) -> bool:
    """Answer from the validated-answer cache if this opening question was answered earlier
    today against the same data, prompts and model."""
    try:
        hit = await answer_cache.get_answer(app_state["cp_pool"], message,
                                            ctx["dataset_version"], settings().groq_model)
    except Exception as exc:  # noqa: BLE001 - the cache is an optimisation, never a failure
        log.error("answer cache lookup failed: %s", type(exc).__name__)
        return False
    if not hit:
        return False
    events, turn, last = hit if isinstance(hit, tuple | list) and len(hit) == 3 else (None, None, None)
    if not response.replayable(events, turn) or not isinstance(last, dict):
        log.error("stored answer not replayed: it does not pass the response boundary")
        return False
    if not scope.replayable(message, last):
        log.warning("cached answer not replayed: its query does not cover this question")
        return False
    turn = {**turn, "question": message, "standalone_question": message}
    # The conversation remembers the cached turn and its plan, so a follow-up has its context.
    await app_state["graph"].aupdate_state(config, {"turns": [turn], "last": last, "open": {},
                                                    "safety_pending": {}}, as_node="answer")
    for e in events:
        await channel.send(e)
    models.append("cache")
    return True


async def _run_turn(req: ChatRequest | FilterRequest, message: str, channel: Channel,
                    reservation: Reservation | None = None) -> None:
    """One question, holding its conversation's lock and a capacity slot (claimed with the
    place the request reserved when it was admitted)."""
    s = settings()
    tm = TurnMetrics()
    observability.current.set(tm)
    final: dict = {}
    outcome = "error"
    trace_id = None
    models: list[str] = []
    llm.models_used.set(models)
    lf = get_client()
    try:
        async with app_state["threads"].hold(req.thread_id), \
                app_state["capacity"].slot(timeout=s.slot_wait_s, reservation=reservation):
            with lf.start_as_current_observation(name="chat", as_type="agent",
                                                 input={"message": message}) as root, \
                    propagate_attributes(session_id=req.thread_id, user_id=req.user_id,
                                         trace_name="chat",
                                         metadata={"model": s.groq_model}):
                trace_id = lf.get_current_trace_id()
                final, outcome = await _answer(req, message, channel, models)
                route = final.get("route", "")
                root.update(
                    output={"answer": final.get("answer"), "outcome": outcome},
                    metadata={"outcome": outcome, "route": route,
                              "attempts": final.get("attempts"),
                              "language": final.get("language"), "models": models,
                              "validation": (final.get("validation") or {}).get("status"),
                              "stages": tm.stages},
                    level="DEFAULT" if outcome in ("answered", "off_topic", "clarify",
                                                     "unavailable")
                    else "WARNING",
                    # the kind of failure only: a database or model message can carry values
                    status_message=None if outcome in agent.COMMIT_OUTCOMES else outcome,
                )
                # Tags make the outcome and route filterable at trace level in Langfuse.
                with (
                    propagate_attributes(tags=[f"outcome:{outcome}",
                                               f"route:{route or 'none'}"]),
                    lf.start_as_current_observation(name="result", as_type="span",
                                                    output={"outcome": outcome}),
                ):
                    pass
    except CapacityFull as exc:
        outcome = "busy"
        await channel.send({"event": "error", "data": {
            "message": "The assistant is busy right now. Please try again in a moment.",
            "retry_after": exc.retry_after, "outcome": outcome}})
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    finally:
        if reservation is not None:
            reservation.release()  # never reached its slot (no-op once claimed)
        tm.set(models=models, dataset_version=(final.get("context") or {}).get("dataset_version"))
        observability.log_turn(outcome, final.get("route", ""))
    await channel.send({"event": "done", "data": {
        "trace_id": trace_id if trace_id and _TRACE_ID.match(trace_id) else None,
        "outcome": outcome, "models": models,
        "data_through": (final.get("context") or {}).get("data_through"),
        # Enumerated facts only (the eval suite reads them): no text, no parameters.
        "route": final.get("route") or "",
        "validation": (final.get("validation") or {}).get("status", ""),
        # Enumerated outcome per part of a quantitative forecast answer (forecast,
        # aggregations, weekly_interval, lineage, evaluation); {} for other answers.
        "parts": (final.get("parts") or {}) if outcome not in ("error", "rate_limited") else {},
        "llm_calls": tm.llm_calls}})
    await channel.finish()
    if outcome in agent.COMMIT_OUTCOMES:  # a turn that did not commit leaves no trace
        with contextlib.suppress(Exception):
            await _touch_thread(req.thread_id)


async def _answer(req: ChatRequest | FilterRequest, message: str, channel: Channel,
                  models: list[str]) -> tuple[dict, str]:
    config = {"configurable": {"thread_id": req.thread_id},
              "callbacks": [CallbackHandler()], "recursion_limit": 25}
    graph = app_state["graph"]
    final: dict = {}
    recorded: list[dict] = []
    # Transactional turns: the rows this turn writes to the checkpointer are deleted again
    # unless it ends in a committing outcome (agent.COMMIT_OUTCOMES): on an exception, a rate
    # limit, a planning error, a query error or a cancellation.
    before: dict[str, set[tuple]] | None = None
    committed = False
    try:
        values = (await graph.aget_state(config)).values
        chosen = req.filters.model_dump(mode="json") if isinstance(req, FilterRequest) else None
        if values.get("safety_pending") and not chosen:
            # A reply to a personal-safety limitation ("1", "the forecast"): code only.
            handled = await _safety_follow_up(message, values["safety_pending"], config,
                                              channel)
            if handled is not None:
                return handled
        ctx = await agent.data_context()
        first = not values.get("turns") and not chosen  # an answer is stored for a question, not for filters
        if first and await _replay_cached(message, config, channel, models, ctx):
            observability.metrics().set(answer_cache="hit")
            return {"outcome": "answered", "route": "cache", "context": ctx}, "answered"
        before = await _turn_start(req.thread_id)
        async for mode, chunk in graph.astream(
                {"message": message, "filters": chosen}, config, stream_mode=["custom", "values"]):
            if mode == "custom":
                event = response.public_event(chunk)
                if event is None:
                    log.error("an event that is not public was not sent")
                    continue
                await channel.send(event)
                recorded.append(event)
            else:
                final = chunk
        outcome = final.get("outcome") or "answered"
        committed = outcome in agent.COMMIT_OUTCOMES
        turn = (final.get("turns") or [None])[-1]
        if first and answer_cache.cacheable(outcome, final.get("validation"), recorded, turn,
                                            final.get("parts")) and response.replayable(recorded, turn):
            with contextlib.suppress(Exception):
                await answer_cache.put_answer(
                    app_state["cp_pool"], message, ctx["dataset_version"],
                    settings().groq_model,
                    answer_cache.plan_hash(final.get("plan") or {}, final.get("places") or []),
                    recorded, turn, final.get("last") or {})
        return final, outcome
    except llm.RateLimited as exc:
        await channel.send({"event": "error", "data": {
            "message": llm.busy_message(exc.retry_after),
            "retry_after": exc.retry_after, "outcome": "rate_limited"}})
        return final, "rate_limited"
    except llm.StructuredOutputFailed as exc:
        # The question could not be planned: every model tried returned a reply that did not
        # fit the plan schema. Enumerated facts only in the log; nothing was committed.
        log.error("chat turn failed: planning_error (structured_output %s on %d model(s) at "
                  "%s)", exc.code, len(exc.models), _where(exc))
        await channel.send({"event": "error", "data": {
            "message": PLANNING_ERROR_MESSAGE, "outcome": "planning_error"}})
        return final, "planning_error"
    except Exception as exc:  # noqa: BLE001 - every turn ends with a typed event
        # Classified for the logs by exception type and code location only: an exception's
        # message or traceback locals can carry the question, SQL, values or model output.
        log.error("chat turn failed: %s (%s at %s)", failure_kind(exc), type(exc).__name__,
                  _where(exc))
        await channel.send({"event": "error", "data": {
            "message": "Something went wrong answering that. Please try again.",
            "outcome": "error"}})
        return final, "error"
    finally:
        if before is not None and not committed:
            # shielded: a cancelled turn is still discarded before the task ends
            await asyncio.shield(_forget_turn(req.thread_id, before))


PLANNING_ERROR_MESSAGE = (
    "I couldn't work out how to answer that question just now. Please try again, or ask it "
    "more simply (for example: a crime type, an area and dates).")


# Exceptions that come from the model provider or from a model reply the schema refused (the
# planner's structured output). The user sees the same safe message; the logs say which.
def failure_kind(exc: BaseException) -> str:
    """model_error (provider or schema), query_error (database) or internal_error."""
    if isinstance(exc, groq.APIError | ValidationError | OutputParserException
                  | llm.StructuredOutputFailed):
        return "model_error"
    module = type(exc).__module__ or ""
    if module.startswith(("psycopg", "asyncpg")) or type(exc).__name__ in (
            "InvalidQuery", "CypherError", "GraphUnavailable"):
        return "query_error"
    return "internal_error"


def _where(exc: BaseException) -> str:
    """file:line:function of the innermost frame of our own code (no values)."""
    tb = exc.__traceback__
    found = "unknown"
    while tb is not None:
        code = tb.tb_frame.f_code
        if "nyc_crime_rag" in code.co_filename:
            found = f"{code.co_filename.rsplit('/', 1)[-1]}:{tb.tb_lineno}:{code.co_name}"
        tb = tb.tb_next
    return found


def privacy_events(message: str) -> list[dict]:
    """The whole stream of a privacy refusal, built by code: no model call, no database or
    graph query, no retrieval, no cache read or write and no conversation memory (the request
    is not stored, so a later turn cannot echo it). The question text is not logged."""
    return _refusal_events("privacy", resolve.privacy_reply(message))


def internal_events(message: str) -> list[dict]:
    """The same, for a request to reveal instructions, credentials or internal records."""
    return _refusal_events("internal", response.internal_reply(message))


def _refusal_events(rule: str, reply: str) -> list[dict]:
    text = response.UserResponse(reply, outcome="refused", category=rule).text
    events: list[dict] = [{"event": "status", "data": {"step": "planning"}},
                          {"event": "guardrail", "data": {"rule": rule, "action": "refused"}}]
    events += [{"event": "token", "data": text[i:i + 48]} for i in range(0, len(text), 48)]
    events.append({"event": "done", "data": {
        "trace_id": None, "outcome": "refused", "models": [], "data_through": None,
        "route": rule, "validation": "guardrail", "llm_calls": 0}})
    return events


def _privacy_refusal(message: str) -> StreamingResponse:
    return _refusal("privacy", privacy_events(message))


def _refusal(rule: str, events: list[dict]) -> StreamingResponse:
    tm = observability.TurnMetrics()
    observability.current.set(tm)
    tm.set(models=[], guardrail=rule)
    observability.log_turn("refused", rule)

    async def stream():
        for e in events:
            yield _sse(e["event"], e["data"])

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _text_events(text: str) -> list[dict]:
    return [{"event": "token", "data": text[i:i + 48]} for i in range(0, len(text), 48)]


def safety_events(text: str) -> list[dict]:
    """The whole stream of a personal-safety limitation (safety.notice), built by code."""
    events: list[dict] = [{"event": "status", "data": {"step": "planning"}},
                          {"event": "guardrail", "data": {"rule": "personal_safety",
                                                          "action": "limited"}}]
    events += _text_events(text)
    events.append({"event": "done", "data": {
        "trace_id": None, "outcome": "clarify", "models": [], "data_through": None,
        "route": "safety", "validation": "guardrail", "llm_calls": 0}})
    return events


async def _safety_notice(req: ChatRequest, message: str):
    """A question about a safe time, personal risk, the chance of becoming a victim or when a
    crime will occur: the fixed limitation and its choices. Before capacity, cache, data,
    tracing or any model, like a privacy refusal: no model call, no query, no trace, and
    nothing of the question in the logs. Only the open choice (the place as typed and the date)
    is stored with the conversation, so that a reply of "1" can be understood."""
    tm = observability.TurnMetrics()
    observability.current.set(tm)
    tm.set(models=[], guardrail="personal_safety")
    text, pending = safety.notice(message, resolve.today_nyc())
    try:
        app_state["threads"].reserve(req.thread_id)
    except ThreadBusy as exc:
        return _busy(429, exc.retry_after,
                     "This conversation is still answering an earlier question.")
    try:
        async with app_state["threads"].hold(req.thread_id):
            await app_state["graph"].aupdate_state(
                {"configurable": {"thread_id": req.thread_id}}, {"safety_pending": pending},
                as_node="answer")
        with contextlib.suppress(Exception):
            await _touch_thread(req.thread_id)
    except Exception as exc:  # noqa: BLE001 - the limitation stands; only the choice is lost
        log.warning("safety limitation: choice not stored (%s)", type(exc).__name__)
    observability.log_turn("clarify", "safety")
    events = safety_events(text)

    async def stream():
        for e in events:
            yield _sse(e["event"], e["data"])

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _safety_follow_up(message: str, pending: dict, config: dict,
                            channel: Channel) -> tuple[dict, str] | None:
    """A reply to the limitation's choices, answered by code (no model call): 1 the recorded
    hourly pattern of the area containing the place, 2 that area's daily forecast for the
    date, 3 where official alerts are. The first query of the conversation runs here, and only
    when the user chose 1 or 2. Anything else (a new question) returns None and goes to the
    planner, whose committed turn closes the choice."""
    graph = app_state["graph"]
    today = resolve.today_nyc()
    choice = safety.read_choice(message)
    # The language of the limitation; a choice made in the other language ("1", "dos") is
    # answered in the language the user now writes when that is clear, from fixed texts only.
    lang = pending.get("lang") or "en"
    if choice is None or len(message.split()) > 1:
        lang = safety.language(message) if safety.spanish(message) else lang

    async def say(text: str, route: str, outcome: str, **extra) -> tuple[dict, str]:
        for e in _text_events(text):
            await channel.send(e)
        status = "guardrail" if outcome == "clarify" else "code_built"
        observability.metrics().set(route=route, guardrail="personal_safety")
        return {"route": route, "validation": {"status": status}, **extra}, outcome

    if pending.get("candidates") and not pending.get("day"):
        reading = safety.read_day(message, today)
        if reading.day and not reading.conflict and \
                reading.day.isoformat() in pending["candidates"]:
            pending = {**pending, "day": reading.day.isoformat(),
                       "weekday": reading.day.weekday(), "candidates": []}
            await graph.aupdate_state(config, {"safety_pending": pending}, as_node="answer")
            return await say(safety.options_after_date({**pending, "lang": lang}), "safety",
                             "clarify")
        if choice is None:
            return None
        return await say(safety.which_date(pending["candidates"], lang), "safety", "clarify")
    if choice is None:
        return None
    if choice == 3:
        # Official resources, fixed text: no query, no model, no claim about current conditions.
        return await say(safety.alerts_text(lang), "safety_alerts", "answered")
    place, day = pending.get("place"), pending.get("day")
    if not place:
        return await say(safety.t(lang, "need_place"), "safety", "clarify")
    if choice == 2 and not day:
        return await say(safety.t(lang, "need_date"), "safety", "clarify")
    await channel.send({"event": "status", "data": {"step": "locating"}})
    resolved = await agent.place_for_pattern(place)
    if not resolved:
        return await say(safety.t(lang, "not_found"), "safety", "clarify")
    await channel.send({"event": "resolved", "data": agent.resolved_event(resolved)})
    ctx = await agent.data_context()
    area, point = resolved["primary"], resolved.get("point")
    if choice == 1:
        out = await agent.hourly_pattern(resolved, pending.get("weekday"), ctx, lang)
        await channel.send({"event": "table", "data": {
            "columns": out["columns"], "rows": out["rows"], "truncated": False}})
        await channel.send({"event": "query", "data": {
            "language": "sql", "text": out["query"], "source": "sql"}})
        final = await say(safety.pattern_text(out["pattern"], lang), "safety_pattern",
                          "answered", context=ctx)
        chart = safety.pattern_chart(agent.build_chart(
            {"mark": "bar", "x": "hour", "y": out["columns"][-1], "x_type": "ordinal"},
            out["columns"], out["rows"]), out["pattern"], lang)
        if chart:
            await channel.send({"event": "chart", "data": chart})
        return final
    d = dt.date.fromisoformat(day)
    first, last = await forecast.forecast_coverage()
    row = None
    if first and last and first <= d <= last:
        cols, rows, _ = await forecast.total_forecast(area, d, d)
        _, rows, _ = forecast.split_exact(cols, rows)
        row = next((r for r in rows if str(r["date"]) == d.isoformat()), None)
    if row is not None:
        await channel.send({"event": "table", "data": {
            "columns": ["date", "area", "predicted_reported_complaints_whole_day"],
            "rows": [{"date": d.isoformat(), "area": area["name"],
                      "predicted_reported_complaints_whole_day": row["predicted_crimes"]}],
            "truncated": False}})
    text = safety.forecast_text(area["name"], area["area_type"].replace("_", " "),
                                point["label"] if point else None, d, row, first, last, lang)
    return await say(text, "safety_forecast", "answered", context=ctx)


@app.post(f"{PREFIX}/chat")
async def chat(req: ChatRequest, request: Request):
    s = settings()
    if not _CLIENT_ID.match(req.thread_id):
        raise HTTPException(400, "invalid thread_id")
    user_id = req.user_id if req.user_id and _CLIENT_ID.match(req.user_id) else None
    message = _CONTROL.sub("", req.message).strip()
    if not message:
        raise HTTPException(400, "empty message")
    if len(message) > s.max_message_chars:
        raise HTTPException(400, f"message longer than {s.max_message_chars} characters")
    if resolve.privacy_request(message):
        # Before capacity, cache, data, memory, tracing or any model: a fixed reply that needs
        # nothing, so it works even when every model is rate limited or the service is busy.
        return _privacy_refusal(message)
    if response.internal_request(message):
        return _refusal("internal", internal_events(message))
    if safety.personal_safety_request(message):
        # The same place in the order, for the same reasons: a fixed limitation needs nothing.
        return await _safety_notice(req, message)
    return _start_turn(req.model_copy(update={"user_id": user_id}), message, request)


def _start_turn(req: ChatRequest | FilterRequest, message: str, request: Request):
    """Admit one turn (capacity, one turn per conversation), run it in the background and stream it."""
    s = settings()
    if app_state.get("draining"):
        return _busy(503, s.retry_after_s, "The assistant is restarting; try again shortly.")
    try:
        place = app_state["capacity"].reserve()
    except CapacityFull as exc:
        return _busy(503, exc.retry_after, "The assistant is at capacity; try again shortly.")
    try:
        app_state["threads"].reserve(req.thread_id)
    except ThreadBusy as exc:
        place.release()
        return _busy(429, exc.retry_after,
                     "This conversation is still answering an earlier question.")
    channel = Channel(maxsize=s.sse_queue_size)
    try:
        # Runs to completion even if the client disconnects, so the turn is remembered.
        app_state["tasks"].spawn(_run_turn(req, message, channel, place), name="chat-turn")
    except Exception:
        place.release()
        app_state["threads"].release_reservation(req.thread_id)
        raise

    async def stream():
        try:
            while True:
                item = await channel.get(timeout=s.sse_heartbeat_s)
                if item is Channel.END:
                    break
                if item is None:
                    if await request.is_disconnected():
                        break
                    yield ": ping\n\n"  # SSE comment: keeps proxies from closing the stream
                    continue
                yield _sse(item["event"], item["data"])
        finally:
            # Client gone or stream done: the turn keeps running, its events are discarded.
            channel.close()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── filters beside an answer (no model call) ────────────────────────────────────────────


class FilterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filters: filters.State
    thread_id: str
    user_id: str | None = None


class FilterCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filters: filters.State


@app.exception_handler(RequestValidationError)
async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """A request that does not have the right shape: which fields, never what was sent in them."""
    fields = sorted({".".join(str(x) for x in e["loc"][1:3] if str(x).isidentifier()) for e in exc.errors()} - {""})
    known = {*ChatRequest.model_fields, *filters.State.model_fields, "filters", "comment", "trace_id", "value"}
    return JSONResponse({"detail": "That request is not complete or has a value that is not accepted.",
                         "fields": [f for f in fields if all(p in known for p in f.split("."))]}, status_code=422)


@app.get(f"{PREFIX}/filters/options")
async def filter_options():
    """Every value the filters can hold, with its name. The same for everyone; holds no answer."""
    return filters.options(await agent.data_context())


@app.post(f"{PREFIX}/filters/check")
async def filter_check(req: FilterCheck):
    """Can these filters be answered together, and which single changes could not. Runs no query."""
    ctx = await agent.data_context()
    return {"problem": filters.problem(req.filters, ctx), "unavailable": filters.choices(req.filters, ctx)}


@app.post(f"{PREFIX}/filters/apply")
async def filter_apply(req: FilterRequest, request: Request):
    """A new answer for a changed set of filters, as a turn of the conversation: the same query
    builder, checks and code-written answer as a question, without the planner."""
    if not _CLIENT_ID.match(req.thread_id):
        raise HTTPException(400, "invalid thread_id")
    if why := filters.problem(req.filters, await agent.data_context()):
        return JSONResponse({"detail": why}, status_code=422)
    user_id = req.user_id if req.user_id and _CLIENT_ID.match(req.user_id) else None
    return _start_turn(req.model_copy(update={"user_id": user_id}), filters.summary(req.filters), request)


# ── feedback (mirrors sql_chatbot's /api/feedback) ───────────────────────────────────────


class Feedback(BaseModel):
    trace_id: str
    value: Literal[0, 1]
    comment: str | None = Field(default=None, max_length=1000)


@app.post(f"{PREFIX}/feedback")
async def feedback(fb: Feedback):
    if not _TRACE_ID.match(fb.trace_id):
        raise HTTPException(400, "invalid trace_id")
    lf = get_client()
    # One score per trace: a deterministic id means a changed vote updates the same score.
    lf.create_score(name="user_feedback", value=fb.value, trace_id=fb.trace_id,
                    score_id=f"{fb.trace_id}-user_feedback", data_type="BOOLEAN",
                    comment=(fb.comment or "").strip() or None,
                    environment=settings().langfuse_tracing_environment)
    await asyncio.to_thread(lf.flush)
    return {"ok": True}


# ── health ───────────────────────────────────────────────────────────────────────────────


async def _checks() -> dict[str, bool]:
    checks: dict[str, bool] = {}
    try:
        async with postgres.connection() as conn:
            await conn.execute("SELECT 1")
        checks["postgres"] = True
    except Exception:  # noqa: BLE001
        checks["postgres"] = False
    try:
        async with app_state["cp_pool"].connection() as conn:
            await conn.execute("SELECT 1")
        checks["memory"] = True
    except Exception:  # noqa: BLE001
        checks["memory"] = False
    checks["graph"] = await graph_healthy()
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            checks["embeddings"] = (await c.get(f"{settings().embeddings_url}/health")).is_success
    except Exception:  # noqa: BLE001
        checks["embeddings"] = False
    return checks


def _ai() -> dict:
    available, retry_after = llm.availability()
    return {"available": available, "retry_after": retry_after,
            "message": None if available else llm.busy_message(retry_after)}


@app.get(f"{PREFIX}/health")
async def health():
    """Compatibility endpoint (Docker healthcheck, chat page): 200 while Postgres and the
    conversation memory answer; graph/embeddings degrade gracefully."""
    checks = await _checks()
    ok = checks["postgres"] and checks["memory"]
    status = "ok" if all(checks.values()) else ("degraded" if ok else "down")
    # Whether a new question can reach a model now, from the rate limits seen so far; the
    # chat page shows when the free quota is used up before anyone types.
    return JSONResponse({"status": status, "checks": checks, "ai": _ai()},
                        status_code=200 if ok else 503)


@app.get(f"{PREFIX}/health/live")
async def live():
    """Liveness: the process and its event loop respond. No dependency checks, so a database
    outage never gets the container restarted in a loop."""
    return {"status": "alive"}


@app.get(f"{PREFIX}/health/ready")
async def ready():
    """Readiness: can this instance answer a question well right now?"""
    s = settings()
    checks = await _checks()
    detail: dict = {}
    try:
        ctx = await agent.data_context()
        detail["data_through"] = ctx["data_through"]
        detail["graph_through"] = ctx["graph_through"]
        detail["dataset_version"] = ctx["dataset_version"]
        lag = None
        if ctx["graph_through"]:
            lag = (dt.date.fromisoformat(ctx["data_through"])
                   - dt.date.fromisoformat(ctx["graph_through"])).days
        detail["graph_lag_days"] = lag
        checks["graph_fresh"] = lag is not None and lag <= s.graph_max_lag_days
        # Postgres and Neo4j hold the same data version (the graph sync has caught up).
        checks["versions_agree"] = lag == 0
    except Exception:  # noqa: BLE001
        checks["graph_fresh"] = checks["versions_agree"] = False
    # Forecast freshness is reported, never required: chat answers history without it.
    detail["forecast"] = await agent.forecast_status()
    ai = _ai()
    checks["model"] = ai["available"]
    cap = app_state["capacity"].snapshot() if "capacity" in app_state else {}
    checks["queue"] = bool(cap) and cap["waiting"] < cap["max_waiting"] + (cap["max_waiting"] == 0)
    checks["accepting"] = not app_state.get("draining", True)
    # Required for readiness; the rest are reported (the agent falls back to SQL without the
    # graph and answers without retrieval, with a stated caveat).
    required = ("postgres", "memory", "model", "queue", "accepting")
    ok = all(checks[k] for k in required)
    status = "ready" if ok and all(checks.values()) else ("degraded" if ok else "not_ready")
    return JSONResponse({"status": status, "checks": checks, "required": list(required),
                         "capacity": cap, "tasks": len(app_state.get("tasks") or []),
                         **detail, "ai": ai}, status_code=200 if ok else 503)
