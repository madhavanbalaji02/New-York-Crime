"""Groq chat models with the free-tier-aware rate-limit policy.

Policy (DESIGN.md section 2): on HTTP 429, wait for `retry-after` once if it is at most
rate_limit_max_wait_s. Otherwise the model is marked busy until its retry-after has passed and
the call moves to the next model in groq_fallback_models (gpt-oss-20b by default: the same
family, so structured output and reasoning effort behave the same, with its own free quota).
When every model is busy, RateLimited says how long until the first one frees up, so the chat
can give a real wait instead of "try again in a minute" when a daily limit is used up.
LangChain's own retries are disabled (max_retries=0) so the policy is in one place.

Structured output: when a model's reply does not fit the requested JSON schema (Groq's 400
`json_validate_failed`, or LangChain refusing to parse it), the same request moves to the next
model once; the failed model is not marked busy (it is not out of quota). When every model it
was tried on failed that way, StructuredOutputFailed is raised for the caller to answer with a
controlled message. Other errors (authentication, permission, any other bad request) are never
retried. Failures are logged by category, exception class, provider error code, model and call
site only: never the provider's response body, the model's failed generation or any prompt.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import groq
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from nyc_crime_rag.config import settings

log = logging.getLogger(__name__)

# Groq error codes meaning "the reply did not fit the schema" (the request itself was fine).
SCHEMA_ERROR_CODES = frozenset({"json_validate_failed"})
# Models a schema failure may move to after the first: the configured fallback, once.
MAX_SCHEMA_ATTEMPTS = 2
_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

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


class StructuredOutputFailed(Exception):
    """Every model tried returned a reply that does not fit the schema. Carries enumerated
    facts only (never the reply or the provider's message)."""

    def __init__(self, models: list[str], code: str):
        super().__init__(f"structured output failed on {len(models)} model(s) ({code})")
        self.models = list(models)
        self.code = code


def provider_code(exc: BaseException) -> str:
    """The provider's error code ("json_validate_failed") when it is a plain identifier, else
    a fixed label. Read from the parsed body's `code` field only; the body is never logged."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        code = inner.get("code")
        if isinstance(code, str) and _CODE.match(code):
            return code
    if isinstance(exc, OutputParserException):
        return "output_parser"
    if isinstance(exc, ValidationError):
        return "schema_validation"
    return "unknown"


def is_schema_failure(exc: BaseException) -> bool:
    """A reply that did not fit the requested schema: worth one try on the fallback model.
    Authentication, permission, rate limits and other bad requests are not."""
    if isinstance(exc, groq.BadRequestError):
        return getattr(exc, "status_code", None) == 400 and provider_code(exc) in \
            SCHEMA_ERROR_CODES
    return isinstance(exc, OutputParserException | ValidationError)


_POINTER = re.compile(r"'((?:/[^']{0,200})?)' does not validate with (\S{1,300}?):")
_MISSING = re.compile(r"missing propert(?:y|ies): ((?:'[^']{1,64}'(?:, )?)+)")
_RULES = frozenset(["enum", "type", "required", "additionalProperties", "anyOf", "const", "minimum", "maximum", "format", "items"])


def schema_fault(exc: BaseException, schema: type[BaseModel] | None) -> str:
    """Which field of the requested form a rejected reply broke, and which kind of rule: "constraints[].kind:enum".

    For the log. Only names that are fields of our own form and only known rule names are ever returned: not the
    rejected value, not the reply, not the provider's sentence, and not a name the model made up."""
    if schema is None:
        return "unknown"
    fields = _field_names(schema.model_json_schema())
    if isinstance(exc, ValidationError):
        first = exc.errors(include_input=False, include_url=False, include_context=False)[0]
        path, rule = [str(x) for x in first["loc"]], {"missing": "required", "literal_error": "enum"}.get(first["type"], "type")
        return _named(path, rule, fields)
    body = getattr(exc, "body", None)
    inner = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else body
    message = inner.get("message") if isinstance(inner, dict) else None
    if not isinstance(message, str) or not (m := _POINTER.search(message)):
        return "unknown"
    rule = m[2].rsplit("/", 1)[-1]
    path = [x for x in m[1].split("/") if x]
    if rule == "required" and (gone := _MISSING.search(message)):
        path.append(re.findall(r"'([^']+)'", gone[1])[0])
    return _named(path, rule, fields)


def _field_names(schema: dict) -> frozenset[str]:
    return frozenset(k for s in (schema, *schema.get("$defs", {}).values()) for k in s.get("properties", {}))


def _named(path: list[str], rule: str, fields: frozenset[str]) -> str:
    out = ""
    for x in path:
        out += "[]" if x.isdigit() else ("." if out else "") + (x if x in fields else "?")
    return f"{out or 'form'}:{rule if rule in _RULES else 'other'}"


def _call_site() -> str:
    """file:function of the first frame of our own code outside this module (no values)."""
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        if "nyc_crime_rag" in name and not name.endswith("llm.py"):
            return f"{name.rsplit('/', 1)[-1]}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "unknown"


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


async def _with_models(call: Callable[[str], Awaitable[Any]], schema: type[BaseModel] | None = None) -> Any:
    """Run call(model_name) on the first model that is not rate limited; a reply that does
    not fit the schema moves to the next model once."""
    max_wait = settings().rate_limit_max_wait_s
    last: groq.RateLimitError | None = None
    schema_failed: list[str] = []
    schema_code = "unknown"
    for name in model_names():
        if _busy_until.get(name, 0.0) > time.monotonic():
            continue
        if len(schema_failed) >= MAX_SCHEMA_ATTEMPTS:
            break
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
            except Exception as exc:
                if not is_schema_failure(exc):
                    raise  # authentication, permission, any other bad request: no retry
                schema_failed.append(name)
                schema_code = provider_code(exc)
                log.warning("model call failed: category=structured_output class=%s code=%s "
                            "model=%s at=%s field=%s", type(exc).__name__, schema_code, name,
                            _call_site(), schema_fault(exc, schema))
                break  # not a capacity problem: the model stays available
    if schema_failed:
        # Raised without the provider's exception attached: its message carries the reply.
        raise StructuredOutputFailed(schema_failed, schema_code) from None
    now = time.monotonic()
    waits = [_busy_until[n] - now for n in model_names() if n in _busy_until]
    retry = max(min(waits), 0.0) if waits else None
    raise RateLimited(str(last)[:300] if last else "all models are rate limited", retry)


async def invoke(model: Model, messages: list[BaseMessage], config=None):
    form = model.structured[0] if getattr(model, "structured", None) else None
    return await _with_models(lambda name: model.build(name).ainvoke(messages, config=config), form)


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
