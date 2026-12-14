"""Groq chat models (gpt-oss-120b) with the free-tier-aware rate-limit policy.

Policy (DESIGN.md section 2): on HTTP 429, wait for `retry-after` once if it is at most
rate_limit_max_wait_s, otherwise raise RateLimited so the answer is a clean "busy, try again".
LangChain's own retries are disabled (max_retries=0) so the policy is in one place.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

import groq
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from nyc_crime_rag.config import settings

log = logging.getLogger(__name__)


class RateLimited(Exception):
    pass


def chat_model(reasoning_effort: str = "low", temperature: float = 0.0) -> ChatGroq:
    s = settings()
    return ChatGroq(
        model=s.groq_model,
        api_key=s.groq_api_key,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_retries=0,
        timeout=s.llm_timeout_s,
    )


def _retry_after(exc: groq.RateLimitError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


async def _with_rate_limit(call):
    for attempt in (1, 2):
        try:
            return await call()
        except groq.RateLimitError as exc:
            wait = _retry_after(exc)
            if attempt == 1 and wait is not None and wait <= settings().rate_limit_max_wait_s:
                log.warning("Groq rate limit; waiting %.1fs once", wait)
                await asyncio.sleep(wait)
                continue
            raise RateLimited(str(exc)[:300]) from exc


async def invoke(model, messages: list[BaseMessage], config=None):
    return await _with_rate_limit(lambda: model.ainvoke(messages, config=config))


async def stream_text(model: ChatGroq, messages: list[BaseMessage], config=None
                      ) -> AsyncIterator[str]:
    """Stream content tokens. A 429 can only occur before the first token arrives."""
    async def first_chunk():
        agen = model.astream(messages, config=config)
        first = await agen.__anext__()
        return agen, first

    agen, first = await _with_rate_limit(first_chunk)
    if first.content:
        yield first.content
    async for chunk in agen:
        if chunk.content:
            yield chunk.content
