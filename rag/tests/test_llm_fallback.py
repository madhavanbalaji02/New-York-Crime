"""Model fallback and the busy message (offline: Groq is faked)."""

import asyncio
from types import SimpleNamespace

import groq
import httpx
import pytest

from nyc_crime_rag import llm


def _limit(retry_after: str) -> groq.RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, headers={"retry-after": retry_after}, request=req)
    return groq.RateLimitError("Rate limit reached: requests per day (RPD)", response=resp,
                               body=None)


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(llm, "settings", lambda: SimpleNamespace(
        groq_model="big", groq_fallback_models=["small"], rate_limit_max_wait_s=20.0))
    llm._busy_until.clear()
    yield
    llm._busy_until.clear()


def test_daily_limit_moves_to_the_fallback_and_remembers():
    calls = []

    async def call(name):
        calls.append(name)
        if name == "big":
            raise _limit("864")
        return f"answer from {name}"

    assert asyncio.run(llm._with_models(call)) == "answer from small"
    # The next question skips the exhausted model instead of asking it again.
    assert asyncio.run(llm._with_models(call)) == "answer from small"
    assert calls == ["big", "small", "small"]


def test_all_models_busy_reports_the_shortest_wait():
    async def call(name):
        raise _limit("864" if name == "big" else "3600")

    with pytest.raises(llm.RateLimited) as err:
        asyncio.run(llm._with_models(call))
    assert 850 < err.value.retry_after <= 864
    assert "about 14 minutes" in llm.busy_message(err.value.retry_after)


def test_short_limit_waits_once_on_the_same_model(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(llm.asyncio, "sleep", lambda s: real_sleep(0))
    calls = []

    async def call(name):
        calls.append(name)
        if len(calls) == 1:
            raise _limit("5")
        return name

    assert asyncio.run(llm._with_models(call)) == "big"
    assert calls == ["big", "big"]


def test_busy_message_wording():
    assert "in a minute" in llm.busy_message(None)
    assert "in a minute" in llm.busy_message(45)
    assert "about 2 hours" in llm.busy_message(7000)
    assert "about 50 minutes" in llm.busy_message(3000)
    assert "about 3 hours" in llm.busy_message(11000)


def test_models_used_records_the_model_that_answered():
    async def call(name):
        if name == "big":
            raise _limit("864")
        return name

    async def turn():
        used: list[str] = []
        llm.models_used.set(used)
        await llm._with_models(call)
        await llm._with_models(call)
        return used

    assert asyncio.run(turn()) == ["small"]


def test_availability_follows_the_rate_limits_seen():
    assert llm.availability() == (True, None)
    llm._busy_until["big"] = llm.time.monotonic() + 3600
    assert llm.availability() == (True, None)  # the fallback model is still free
    llm._busy_until["small"] = llm.time.monotonic() + 600
    free, wait = llm.availability()
    assert not free and 590 < wait <= 600  # the first model to free up
