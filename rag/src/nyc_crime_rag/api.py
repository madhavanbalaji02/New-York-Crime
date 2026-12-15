"""FastAPI app: SSE chat, feedback, health (DESIGN.md section 6). Served under /rag-api/.

Each question runs the LangGraph agent in a background task inside one Langfuse trace
("chat", session_id = thread_id, user_id = anonymous browser id), streaming custom events to
the client through a queue. Memory: LangGraph AsyncPostgresSaver in nyc_crime_chat; threads
idle for more than thread_ttl_hours are deleted by a background sweeper.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from nyc_crime_rag import agent, answer_cache, llm
from nyc_crime_rag.config import settings
from nyc_crime_rag.tools import postgres, retrieval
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
    try:
        await retrieval.check_model()
    except Exception as exc:  # noqa: BLE001 - degrade (no retrieval), don't crash
        log.error("embedding model check failed: %s", exc)
    app_state.update(graph=agent.build_graph(saver), saver=saver, cp_pool=cp_pool)
    sweeper = asyncio.create_task(_sweep_threads())
    try:
        yield
    finally:
        sweeper.cancel()
        get_client().flush()
        await retrieval.close()
        await cp_pool.close()
        await postgres.close_pools()


app = FastAPI(title="NYC crime chatbot", lifespan=lifespan, docs_url=None, redoc_url=None)


async def _touch_thread(thread_id: str) -> None:
    async with app_state["cp_pool"].connection() as conn:
        await conn.execute(
            "INSERT INTO chat_threads (thread_id) VALUES (%s) "
            "ON CONFLICT (thread_id) DO UPDATE SET last_seen = now()", (thread_id,))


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
        except Exception:
            log.exception("thread sweep failed")
        await asyncio.sleep(s.thread_sweep_interval_s)


# ── chat ─────────────────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str
    user_id: str | None = None


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def _replay_cached(message: str, config: dict, queue: asyncio.Queue,
                         models: list[str]) -> bool:
    """Answer from answer_cache if this opening question was answered earlier today."""
    try:
        hit = await answer_cache.get(app_state["cp_pool"], message)
    except Exception:  # the cache is an optimisation, never a failure
        log.exception("answer cache lookup failed")
        return False
    if not hit:
        return False
    events, turn = hit
    # The conversation remembers the cached turn, so a follow-up has its context.
    await app_state["graph"].aupdate_state(config, {"turns": [turn]}, as_node="answer")
    for e in events:
        await queue.put(e)
    models.append("cache")
    return True


async def _run_turn(req: ChatRequest, message: str, queue: asyncio.Queue) -> None:
    lf = get_client()
    final: dict = {}
    outcome = "error"
    trace_id = None
    models: list[str] = []
    llm.models_used.set(models)
    with lf.start_as_current_observation(name="chat", as_type="agent",
                                         input={"message": message}) as root, \
            propagate_attributes(session_id=req.thread_id, user_id=req.user_id,
                                 trace_name="chat",
                                 metadata={"model": settings().groq_model}):
        trace_id = lf.get_current_trace_id()
        config = {"configurable": {"thread_id": req.thread_id},
                  "callbacks": [CallbackHandler()], "recursion_limit": 25}
        graph = app_state["graph"]
        recorded: list[dict] = []
        try:
            first = not (await graph.aget_state(config)).values.get("turns")
            if first and await _replay_cached(message, config, queue, models):
                final, outcome = {"outcome": "answered", "route": "cache"}, "answered"
            else:
                async for mode, chunk in graph.astream(
                        {"message": message}, config, stream_mode=["custom", "values"]):
                    if mode == "custom":
                        await queue.put(chunk)
                        recorded.append(chunk)
                    else:
                        final = chunk
                outcome = final.get("outcome") or "answered"
                turn = (final.get("turns") or [None])[-1]
                if first and answer_cache.cacheable(outcome, recorded, turn):
                    with contextlib.suppress(Exception):
                        await answer_cache.put(app_state["cp_pool"], message, recorded, turn)
        except llm.RateLimited as exc:
            outcome = "rate_limited"
            await queue.put({"event": "error", "data": {
                "message": llm.busy_message(exc.retry_after),
                "retry_after": exc.retry_after, "outcome": outcome}})
        except Exception:
            log.exception("chat turn failed")
            await queue.put({"event": "error", "data": {
                "message": "Something went wrong answering that. Please try again.",
                "outcome": outcome}})
        finally:
            route = final.get("route", "")
            root.update(
                output={"answer": final.get("answer"), "outcome": outcome},
                metadata={"outcome": outcome, "route": route,
                          "attempts": final.get("attempts"), "language": final.get("language"),
                          "models": models},
                level="DEFAULT" if outcome in ("answered", "off_topic") else "WARNING",
                status_message=final.get("error"),
            )
            # Tags make the outcome and route filterable at trace level in Langfuse.
            with (
                propagate_attributes(tags=[f"outcome:{outcome}", f"route:{route or 'none'}"]),
                lf.start_as_current_observation(name="result", as_type="span",
                                                output={"outcome": outcome}),
            ):
                pass
    await queue.put({"event": "done", "data": {
        "trace_id": trace_id if trace_id and _TRACE_ID.match(trace_id) else None,
        "outcome": outcome, "models": models,
        "data_through": (final.get("context") or {}).get("data_through")}})
    await queue.put(None)
    with contextlib.suppress(Exception):
        await _touch_thread(req.thread_id)


@app.post(f"{PREFIX}/chat")
async def chat(req: ChatRequest):
    s = settings()
    if not _CLIENT_ID.match(req.thread_id):
        raise HTTPException(400, "invalid thread_id")
    user_id = req.user_id if req.user_id and _CLIENT_ID.match(req.user_id) else None
    message = _CONTROL.sub("", req.message).strip()
    if not message:
        raise HTTPException(400, "empty message")
    if len(message) > s.max_message_chars:
        raise HTTPException(400, f"message longer than {s.max_message_chars} characters")
    req = req.model_copy(update={"user_id": user_id})
    queue: asyncio.Queue = asyncio.Queue()
    # Runs to completion even if the client disconnects, so the turn is remembered.
    asyncio.create_task(_run_turn(req, message, queue))

    async def stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield _sse(item["event"], item["data"])

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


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


@app.get(f"{PREFIX}/health")
async def health():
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
    # Postgres + memory are required; graph/embeddings degrade gracefully (SQL fallback).
    ok = checks["postgres"] and checks["memory"]
    status = "ok" if all(checks.values()) else ("degraded" if ok else "down")
    # Whether a new question can reach a model now, from the rate limits seen so far; the
    # chat page shows when the free quota is used up before anyone types.
    available, retry_after = llm.availability()
    ai = {"available": available, "retry_after": retry_after,
          "message": None if available else llm.busy_message(retry_after)}
    return JSONResponse({"status": status, "checks": checks, "ai": ai},
                        status_code=200 if ok else 503)
