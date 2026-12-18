"""Capacity limits, per-conversation locks, the task registry, the SSE channel and the
/chat and health endpoints' backpressure behaviour (no database, no model)."""

import asyncio

import httpx
import pytest

from nyc_crime_rag import api
from nyc_crime_rag.concurrency import (
    Capacity,
    CapacityFull,
    Channel,
    TaskRegistry,
    ThreadBusy,
    ThreadLocks,
)
from nyc_crime_rag.config import Settings

pytestmark = pytest.mark.asyncio
THREAD = "thread-abcdefgh"


def _settings(**kw) -> Settings:
    return Settings(groq_api_key="test", agent_pg_user="test", agent_pg_password="test",
                    checkpoint_postgres_uri="postgresql://test", **kw)


# ── primitives ──


async def test_capacity_refuses_beyond_active_plus_waiting():
    cap = Capacity(max_active=1, max_waiting=1, retry_after=7)
    release = asyncio.Event()

    async def hold():
        async with cap.slot():
            await release.wait()

    t1 = asyncio.create_task(hold())
    await asyncio.sleep(0)
    t2 = asyncio.create_task(hold())  # waits for the slot
    await asyncio.sleep(0)
    assert cap.snapshot()["active"] == 1 and cap.snapshot()["waiting"] == 1
    with pytest.raises(CapacityFull) as exc:
        cap.check()
    assert exc.value.retry_after == 7
    release.set()
    await asyncio.gather(t1, t2)
    assert cap.snapshot()["active"] == 0 and cap.snapshot()["waiting"] == 0


async def test_reservations_count_against_capacity_before_the_turn_starts():
    """A burst is refused at the door: places reserved by admitted requests are taken even
    though their turns have not claimed a slot yet."""
    cap = Capacity(max_active=1, max_waiting=1, retry_after=5)
    a, b = cap.reserve(), cap.reserve()
    with pytest.raises(CapacityFull):
        cap.reserve()
    assert cap.snapshot()["reserved"] == 2
    b.release()
    b.release()  # idempotent
    assert cap.reserved == 1
    async with cap.slot(reservation=a):  # the reservation becomes the slot, no re-check
        assert cap.reserved == 0 and cap.active == 1
        c = cap.reserve()  # one queue place left
        with pytest.raises(CapacityFull):
            cap.reserve()
        c.release()
    assert (cap.active, cap.waiting, cap.reserved) == (0, 0, 0)


async def test_chat_refuses_a_burst_with_503_not_an_in_stream_error(app_env, monkeypatch):
    started = asyncio.Event()

    async def slow_turn(req, message, channel, reservation=None):
        async with app_env["capacity"].slot(reservation=reservation):
            started.set()
            await asyncio.sleep(0.05)
            await channel.send({"event": "done", "data": {"outcome": "answered"}})
            await channel.finish()

    monkeypatch.setattr(api, "_run_turn", slow_turn)
    body2 = {**BODY, "thread_id": THREAD[:-1] + "x"}
    async with _client() as c:
        r1, r2 = await asyncio.gather(c.post("/rag-api/chat", json=BODY),
                                      c.post("/rag-api/chat", json=body2))
    codes = sorted([r1.status_code, r2.status_code])
    assert codes == [200, 503]  # capacity 1 + 0 waiting: the second is refused at the door
    refused = r1 if r1.status_code == 503 else r2
    assert refused.headers["Retry-After"] == "13"
    assert app_env["capacity"].snapshot()["reserved"] == 0


async def test_capacity_wait_times_out_as_capacity_full():
    cap = Capacity(max_active=1, max_waiting=5)
    async with cap.slot():
        with pytest.raises(CapacityFull):
            async with cap.slot(timeout=0.01):
                pass
    assert cap.waiting == 0


async def test_thread_lock_serialises_one_conversation_and_bounds_pending():
    locks = ThreadLocks(max_pending_per_thread=2)
    order: list[str] = []
    locks.reserve(THREAD)
    locks.reserve(THREAD)
    with pytest.raises(ThreadBusy):
        locks.reserve(THREAD)
    locks.reserve("other-thread-1")  # other conversations are independent

    async def turn(name: str):
        async with locks.hold(THREAD):
            order.append(f"{name}-start")
            await asyncio.sleep(0.01)
            order.append(f"{name}-end")

    await asyncio.gather(turn("a"), turn("b"))
    assert order == ["a-start", "a-end", "b-start", "b-end"]
    locks.release_reservation("other-thread-1")
    assert len(locks) == 0  # locks are dropped once unused


async def test_task_registry_keeps_references_and_drains_on_shutdown():
    reg = TaskRegistry()
    done = []

    async def quick():
        await asyncio.sleep(0.01)
        done.append(1)

    async def forever():
        await asyncio.sleep(3600)

    reg.spawn(quick(), name="quick")
    slow = reg.spawn(forever(), name="forever")
    assert len(reg) == 2
    await reg.shutdown(grace_s=0.1)
    assert done == [1] and slow.cancelled()
    await asyncio.sleep(0)
    assert len(reg) == 0


async def test_channel_heartbeat_backpressure_and_close():
    ch = Channel(maxsize=1, put_timeout_s=0.05)
    assert await ch.get(timeout=0.01) is None  # nothing yet: time for a heartbeat
    await ch.send({"event": "a"})
    await ch.send({"event": "b"})  # the client stopped reading: times out, channel closes
    assert ch.closed and ch.dropped == 1
    await ch.send({"event": "c"})  # after close, events are dropped, never block the turn
    assert ch.dropped == 2


# ── endpoints ──


@pytest.fixture
def app_env(monkeypatch):
    s = _settings(sse_heartbeat_s=0.02, retry_after_s=11)
    monkeypatch.setattr(api, "settings", lambda: s)
    state = {"capacity": Capacity(1, 0, retry_after=13), "threads": ThreadLocks(1),
             "tasks": TaskRegistry(), "draining": False}
    monkeypatch.setattr(api, "app_state", state)
    return state


def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://t")


BODY = {"message": "How many robberies in 2024?", "thread_id": THREAD}


async def test_chat_streams_with_heartbeats(app_env, monkeypatch):
    async def fake_turn(req, message, channel, reservation=None):
        async with app_env["threads"].hold(req.thread_id), \
                app_env["capacity"].slot(reservation=reservation):
            await asyncio.sleep(0.07)  # longer than the heartbeat interval
            await channel.send({"event": "token", "data": "Hi"})
            await channel.send({"event": "done", "data": {"outcome": "answered"}})
            await channel.finish()

    monkeypatch.setattr(api, "_run_turn", fake_turn)
    async with _client() as c:
        r = await c.post("/rag-api/chat", json=BODY)
    assert r.status_code == 200
    assert ": ping" in r.text and "event: token" in r.text and "event: done" in r.text


async def test_chat_503_with_retry_after_when_at_capacity(app_env):
    app_env["capacity"].active = 1  # one running, no waiting room
    async with _client() as c:
        r = await c.post("/rag-api/chat", json=BODY)
    assert r.status_code == 503 and r.headers["Retry-After"] == "13"


async def test_chat_429_when_the_conversation_is_busy(app_env):
    app_env["threads"].reserve(THREAD)
    async with _client() as c:
        r = await c.post("/rag-api/chat", json=BODY)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0


async def test_chat_503_while_draining(app_env):
    app_env["draining"] = True
    async with _client() as c:
        r = await c.post("/rag-api/chat", json=BODY)
    assert r.status_code == 503 and r.headers["Retry-After"] == "11"


async def test_live_has_no_dependencies(app_env):
    async with _client() as c:
        r = await c.get("/rag-api/health/live")
    assert r.status_code == 200 and r.json() == {"status": "alive"}


async def test_ready_reports_graph_freshness_versions_and_queue(app_env, monkeypatch):
    async def checks():
        return {"postgres": True, "memory": True, "graph": True, "embeddings": True}

    async def ctx():
        return {"data_through": "2026-11-27", "graph_through": "2026-11-20",
                "dataset_version": "pg:2026-11-27;graph:2026-11-20"}

    async def stale_forecasts():
        return {"status": "stale", "through": "2026-11-30", "days_ahead": -1}

    monkeypatch.setattr(api, "_checks", checks)
    monkeypatch.setattr(api.agent, "data_context", ctx)
    monkeypatch.setattr(api.agent, "forecast_status", stale_forecasts)
    monkeypatch.setattr(api.llm, "availability", lambda: (True, 0))
    async with _client() as c:
        r = await c.get("/rag-api/health/ready")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "degraded"
    assert body["graph_lag_days"] == 7 and body["checks"]["graph_fresh"] is True
    assert body["checks"]["versions_agree"] is False
    # Forecast freshness is reported, never a check: stale forecasts don't fail readiness.
    assert body["forecast"]["status"] == "stale" and "forecast" not in body["checks"]

    monkeypatch.setattr(api.llm, "availability", lambda: (False, 60))
    async with _client() as c:
        r = await c.get("/rag-api/health/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready"


# ── log hygiene ──


async def test_redact_removes_user_text_coordinates_and_url_queries():
    from nyc_crime_rag.observability import problem_kinds, redact

    msg = ('invalid input syntax for type integer: "123 Main Street" at '
           "http://backend:8000/api/place/geocode?q=123+Main+St near 40.712776, -74.005974 "
           "WHERE x = 'Jane Doe'")
    out = redact(msg)
    for secret in ("Main Street", "Main+St", "40.712776", "74.005974", "Jane Doe"):
        assert secret not in out
    assert "invalid input syntax" in out
    kinds = problem_kinds(["numbers not bound to a validated claim: 5, 47",
                           "'safest': calls an area or time safe",
                           "mentions Queens, which is not part of this question or result",
                           "mentions crime types the question and result don't cover: Burglary"])
    assert kinds == ["unbound_number", "unsupported_claim", "wrong_area", "wrong_crime_type"]
    assert problem_kinds(["claim 2: borough=Queens does not match the referenced row",
                          "figures attached to the wrong row: 4,321",
                          "the claims block is not a JSON object"]) == \
        ["invalid_claim", "wrong_row", "contract"]


async def test_turn_log_line_holds_no_question_text(caplog):
    import logging

    from nyc_crime_rag import observability

    m = observability.TurnMetrics()
    observability.current.set(m)
    with observability.stage("planner"):
        pass
    m.set(route="compiled", follow_up=False)
    with caplog.at_level(logging.INFO, logger="nyc_crime_rag.metrics"):
        observability.log_turn("answered", "compiled")
    line = caplog.records[-1].getMessage()
    assert '"planner"' in line and '"outcome": "answered"' in line
    assert "question" not in line and "message" not in line
