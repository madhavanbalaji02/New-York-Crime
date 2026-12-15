"""Groq chat models with the free-tier-aware rate-limit policy.

Policy (DESIGN.md section 2): on HTTP 429, wait for `retry-after` once if it is at most
rate_limit_max_wait_s. Otherwise the model is marked busy until its retry-after has passed and
the call moves to the next model in groq_fallback_models (gpt-oss-20b by default: the same
family, so structured output and reasoning effort behave the same, with its own free quota).
When every model is busy, RateLimited says how long until the first one frees up, so the chat
can give a real wait instead of "try again in a minute" when a daily limit is used up.
LangChain's own retries are disabled (max_retries=0) so the policy is in one place.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import groq
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from nyc_crime_rag.config import settings

log = logging.getLogger(__name__)

# Seconds to treat a model as busy when Groq gives no retry-after.
_DEFAULT_BUSY_S = 60.0

# model name -> time.monotonic() when it may be tried again
_busy_until: dict[str, float] = {}

# The models that answered calls in the current chat turn; the API sets a fresh list per turn so
# the trace and the reply can say whether the fallback model wrote any of it.
models_used: ContextVar[list[str] | None] = ContextVar("models_used", default=None)


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Model:
    """A model request that can be built for any Groq model name, so a call can move to a
    fallback model. Mirrors the one ChatGroq method the agent chains: with_structured_output."""

    def __init__(self, reasoning_effort: str, temperature: float,
                 structured: tuple[Any, dict] | None = None):
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.structured = structured

    def with_structured_output(self, schema, **kwargs) -> Model:
        return Model(self.reasoning_effort, self.temperature, (schema, kwargs))

    def build(self, name: str):
        s = settings()
        m = ChatGroq(model=name, api_key=s.groq_api_key, temperature=self.temperature,
                     reasoning_effort=self.reasoning_effort, max_retries=0,
                     timeout=s.llm_timeout_s)
        if self.structured:
            schema, kwargs = self.structured
            return m.with_structured_output(schema, **kwargs)
        return m


def chat_model(reasoning_effort: str = "low", temperature: float = 0.0) -> Model:
    return Model(reasoning_effort, temperature)


def model_names() -> list[str]:
    s = settings()
    return [s.groq_model, *[m for m in s.groq_fallback_models if m != s.groq_model]]


def _retry_after(exc: groq.RateLimitError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


async def _with_models(call: Callable[[str], Awaitable[Any]]) -> Any:
    """Run call(model_name) on the first model that is not rate limited."""
    max_wait = settings().rate_limit_max_wait_s
    last: groq.RateLimitError | None = None
    for name in model_names():
        if _busy_until.get(name, 0.0) > time.monotonic():
            continue
        for attempt in (1, 2):
            try:
                result = await call(name)
                _busy_until.pop(name, None)
                used = models_used.get()
                if used is not None and name not in used:
                    used.append(name)
                return result
            except groq.RateLimitError as exc:
                last = exc
                wait = _retry_after(exc)
                if attempt == 1 and wait is not None and wait <= max_wait:
                    log.warning("Groq rate limit on %s; waiting %.1fs once", name, wait)
                    await asyncio.sleep(wait)
                    continue
                _busy_until[name] = time.monotonic() + (wait or _DEFAULT_BUSY_S)
                log.warning("Groq rate limit on %s; busy for %.0fs, trying the next model",
                            name, wait or _DEFAULT_BUSY_S)
                break
    now = time.monotonic()
    waits = [_busy_until[n] - now for n in model_names() if n in _busy_until]
    retry = max(min(waits), 0.0) if waits else None
    raise RateLimited(str(last)[:300] if last else "all models are rate limited", retry)


async def invoke(model: Model, messages: list[BaseMessage], config=None):
    return await _with_models(lambda name: model.build(name).ainvoke(messages, config=config))


async def stream_text(model: Model, messages: list[BaseMessage], config=None
                      ) -> AsyncIterator[str]:
    """Stream content tokens. A 429 can only occur before the first token arrives."""
    async def first_chunk(name: str):
        agen = model.build(name).astream(messages, config=config)
        first = await agen.__anext__()
        return agen, first

    agen, first = await _with_models(first_chunk)
    if first.content:
        yield first.content
    async for chunk in agen:
        if chunk.content:
            yield chunk.content


def availability() -> tuple[bool, float | None]:
    """(a model is free now, seconds until one is if not), from the rate limits seen so far."""
    now = time.monotonic()
    waits = [_busy_until.get(n, 0.0) - now for n in model_names()]
    if any(w <= 0 for w in waits):
        return True, None
    return False, max(min(waits), 0.0)


def busy_message(retry_after: float | None) -> str:
    """What the chat says when every model is rate limited."""
    if retry_after is None or retry_after <= 90:
        return "The assistant is busy right now. Please try again in a minute."
    minutes = round(retry_after / 60)
    if minutes < 90:
        when = f"about {minutes} minutes"
    else:
        hours = round(retry_after / 3600)
        when = f"about {hours} hour{'s' if hours != 1 else ''}"
    return ("The assistant has used up its free AI quota for now. "
            f"Please try again in {when}.")
