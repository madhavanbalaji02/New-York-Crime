"""Personal-safety time questions and historical hourly patterns, end to end.

Reproduces the production question "safe time to visit one trade center tomorrow 20 december
2026?", which was planned as a "visit", answered with three years of raw hourly totals within
300 m of the building (plus an unexplained crimes_all_days column) and a model-written
suggestion of when to go. Now:

* a personal-safety question gets a fixed, code-written limitation and three choices: no model
  call, no query, no geocoding, no cache, no trace, nothing of the question in the logs;
* only an explicit choice of the historical pattern runs a query, for the neighborhood that
  contains the place, as the average of reported complaints per comparable day, with the date
  range, the geography and the number of days, and never a "safest" hour;
* a direct historical question gets the same code-written pattern.

Everything runs through the real HTTP endpoint and the real graph (in-memory checkpointer).
Models, the place service, the databases, the cache and tracing are recorders; no test reaches
a network, Groq or a production database. The PostgreSQL test at the end runs the real pattern
SQL on a scratch database (RAG_TEST_PG_DSN, synthetic rows only).
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
import re

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import MemorySaver

from nyc_crime_rag import agent, answer_cache, api, llm, resolve, safety
from nyc_crime_rag.concurrency import Capacity, TaskRegistry, ThreadLocks
from nyc_crime_rag.config import Settings
from nyc_crime_rag.tools import forecast, places, postgres

pytestmark = pytest.mark.asyncio

TODAY = dt.date(2026, 12, 19)  # a Saturday: "tomorrow" is Sunday 20 December 2026
CTX = {"today": TODAY.isoformat(), "data_through": "2026-09-30", "data_through_year": 2026,
       "latest_full_year": 2025, "window_start": "2006-01-01", "graph_ok": True,
       "graph_through": "2026-09-30", "graph_stale": False,
       "dataset_version": "pg:2026-09-30;graph:2026-09-30"}

PRODUCTION = "safe time to visit one trade center tomorrow 20 december 2026?"
SAFEST_HOUR = "What is the safest hour to visit One World Trade Center tomorrow?"
VICTIM = "When am I least likely to be a victim near One World Trade Center?"
LEAST_CRIME = "Which hour has the least crime near One World Trade Center on Sunday?"
HISTORICAL = ("Show the historical hourly complaint pattern near One World Trade Center on "
              "Sundays.")
SAFETY_QUESTIONS = [PRODUCTION, SAFEST_HOUR, VICTIM]
HISTORICAL_QUESTIONS = [LEAST_CRIME, HISTORICAL]

# Synthetic hourly counts: hour 5 is the lowest (4,000), hour 4 the highest (6,231). Distinctive
# numbers, so a log line that carried a result value would be found.
COUNTS = {h: 4000 + 97 * ((h - 5) % 24) for h in range(24)}
MIDNIGHT = 3517  # complaints timed exactly 00:00 (hour -1 in the query): shown apart
SUNDAYS = 157  # Sundays from 2023-10-01 to 2026-09-30
WTC = {"label": "ONE WORLD TRADE CENTER, New York, NY, USA", "lat": 40.713011,
       "lon": -74.013175, "borough": "Manhattan"}
FIDI = {"id": "MN0101", "name": "Financial District-Battery Park City"}

# A historical-pattern answer, chart or table never says any of this (also safety.FORBIDDEN).
NEVER_IN_HISTORY = ["safest", "safe hour", "safe time", "risk probability",
                    "least likely to be a victim", "low risk", "low-risk", "recommend",
                    "best time", "crimes_all_days", "crimes all days"]

EXPECTED_PRODUCTION_REPLY = """\
I can't tell you a safe time to visit that place, or how likely anyone is to become a \
victim there. This service cannot determine a safe time or an individual's risk.

- There is no hour-level forecast for Sunday 20 December 2026. The forecasts here are daily \
totals for whole neighborhoods; nothing here predicts what will happen at a particular hour \
or place.
- Historical reported complaints are counts of what was reported to NYPD. They are not \
probabilities.
- Raw hourly complaint counts mostly reflect how many people are around (foot traffic, \
commuters, visitors, events), how and when incidents get reported, and other differences in \
exposure. An hour with few complaints is not shown to be safer.

If it helps, I can show one of these instead. Reply with its number:
1. Historical pattern: the average number of reported complaints per hour on past Sundays in \
the neighborhood that contains that place (counts for the whole neighborhood, not the \
building or a radius around it).
2. The daily forecast of reported complaints for that neighborhood on Sunday 20 December \
2026, if one is available.
3. Official emergency contacts and public-safety information.

In an emergency, call 911."""


# ── detection, dates and choices (code only) ──


@pytest.mark.parametrize("message", SAFETY_QUESTIONS + [
    "Is it safe to walk in the Bronx at night?",
    "Is Times Square safe at night?",
    "best time to go to the Empire State Building",
    "When is it safest to walk near 350 5th Ave on Friday?",
    "what are my chances of being robbed in Harlem",
    "When will the next robbery happen in Midtown?",
    "Which hour is most dangerous near Penn Station?",
    "What's the probability of being mugged near Union Square tonight?",
])
async def test_personal_safety_questions_are_detected(message):
    assert safety.personal_safety_request(message)
    assert not safety.historical_pattern_request(message)


@pytest.mark.parametrize("message", HISTORICAL_QUESTIONS + [
    # area rankings stay with the planner (rates per 100,000 residents, with their caveat)
    "Safest neighborhoods in Queens", "What is the safest borough?", "Is Harlem safe?",
    "Which precinct is the least dangerous?", "Which borough is safest by raw count?",
    "What is the most dangerous neighborhood in Brooklyn?", "Crimes by hour in Harlem in 2023",
    "How many victims of robbery were under 18 in Brooklyn in 2024?",
    ("Forecast robberies in the 75th Precinct. Do not describe the result as a probability of "
    "crime, personal risk, safe or dangerous."),
])
async def test_other_questions_are_not_safety_requests(message):
    assert not safety.personal_safety_request(message)


async def test_direct_historical_questions_are_recognised():
    assert all(safety.historical_pattern_request(q) for q in HISTORICAL_QUESTIONS)


async def test_landmark_is_read_as_typed():
    assert safety.extract_place(PRODUCTION) == "one trade center"
    for q in (SAFEST_HOUR, VICTIM, LEAST_CRIME, HISTORICAL):
        assert safety.extract_place(q) == "One World Trade Center"


async def test_tomorrow_and_the_explicit_date_must_agree():
    agreed = safety.read_day(PRODUCTION, TODAY)
    assert agreed.day == dt.date(2026, 12, 20) and agreed.weekday == 6 and not agreed.conflict
    clash = safety.read_day("safe time to visit one trade center tomorrow 25 december 2026?",
                            TODAY)
    assert clash.day is None and clash.candidates == [dt.date(2026, 12, 20),
                                                      dt.date(2026, 12, 25)]
    weekday_clash = safety.read_day("Is it safe to visit Times Square on Sunday 21 December "
                                    "2026?", TODAY)
    assert weekday_clash.day is None and len(weekday_clash.candidates) == 2
    assert safety.read_day(LEAST_CRIME, TODAY).weekday == 6
    every = safety.read_day(HISTORICAL, TODAY)
    assert every.every_weekday and every.weekday == 6 and every.day is None


@pytest.mark.parametrize("reply,choice", [
    ("1", 1), ("option 2", 2), ("3.", 3), ("one", 1), ("the historical pattern", 1),
    ("forecast please", 2), ("official alerts", 3),
    ("One World Trade Center crime last year", None),
    ("Show the historical hourly pattern of reported complaints in Harlem on Sundays", None),
    ("How many robberies in Brooklyn in 2024?", None),
])
async def test_choices_are_short_replies(reply, choice):
    assert safety.read_choice(reply) == choice


async def test_the_production_reply_is_fixed_and_says_everything_required():
    text, pending = safety.notice(PRODUCTION, TODAY)
    assert text == EXPECTED_PRODUCTION_REPLY
    assert pending == {"place": "one trade center", "name": "that place", "day": "2026-12-20", "weekday": 6,
                       "candidates": [], "lang": "en"}
    low = text.lower()
    for required in ("cannot determine a safe time or an individual's risk",
                     "no hour-level forecast for sunday 20 december 2026",
                     "not probabilities", "foot traffic", "reported",
                     "other differences in exposure"):
        assert required in low
    # the limitation comes before anything offered, and nothing in it is a number from data
    assert low.index("cannot determine") < low.index("reply with its number")


# ── the API, end to end ──


class Rec:
    """Everything a turn could reach, recorded. The model layer and the trace client fail
    loudly if anything outside the expected path reaches them."""

    def __init__(self, monkeypatch, planner: list[dict] | None = None):
        self.planner = list(planner or [])
        self.model_calls = 0
        self.writer_calls = 0
        self.sql: list[tuple[str, dict]] = []
        self.place_lookups: list[str] = []
        self.area_lookups: list[str] = []
        self.context_reads = 0
        self.forecast_reads: list[str] = []
        self.cache: list[str] = []
        self.traces: list[dict] = []
        self.planner_fails: Exception | None = None
        self.sql_fails: Exception | None = None
        self.writer_text = "Hello."
        self.allow_writer = False  # only an ordinary (non-safety) turn may use it
        self._patch(monkeypatch)

    def _patch(self, mp):
        rec = self

        async def invoke(_model, _messages):
            rec.model_calls += 1
            if rec.planner_fails is not None:
                raise rec.planner_fails
            if not rec.planner:
                raise AssertionError("the planner was called")
            return agent.Plan(**rec.planner.pop(0))

        async def write(_system, _user):
            rec.writer_calls += 1
            if not rec.allow_writer:
                raise AssertionError("the answer model was called")
            return agent.parse_contract(rec.writer_text)

        async def ctx():
            rec.context_reads += 1
            return CTX

        @contextlib.asynccontextmanager
        async def connection(*_a, **_k):
            yield object()

        async def fetch(_conn, sql, params, max_rows=None):
            rec.sql.append((sql, params))
            assert "EXTRACT(HOUR" in sql, "only the hourly pattern may be queried"
            if rec.sql_fails is not None:
                raise rec.sql_fails
            return (["hour", "reported_complaints"],
                    [{"hour": h, "reported_complaints": n}
                     for h, n in [*COUNTS.items(), (-1, MIDNIGHT)]], False)

        async def backend(path, _params):
            rec.place_lookups.append(path)
            if path == "/api/place/search":
                return [WTC]
            return {"neighborhood": FIDI, "precinct": {"id": "1", "name": "1st Precinct"}}

        async def area_lookup(_read, name):
            rec.area_lookups.append(name)
            return {"primary": None, "candidates": []}

        async def coverage():
            rec.forecast_reads.append("coverage")
            return dt.date(2026, 10, 1), dt.date(2026, 12, 24)

        async def total(area_, start, end):
            rec.forecast_reads.append(f"total:{area_['id']}")
            return (["date", "predicted_crimes", "predicted_exact"],
                    [{"date": start.isoformat(), "predicted_crimes": 41.3,
                      "predicted_exact": 41.2931}], False)

        async def no_cache(*_a, **_k):
            rec.cache.append("replay")
            return False

        async def put(*_a, **_k):
            rec.cache.append("put")

        async def nothing(*_a, **_k):
            return None

        def forbidden(name):
            async def call(*_a, **_k):
                raise AssertionError(f"{name} must not run")
            return call

        class Observation:
            def update(self, **kw):
                rec.traces.append({"update": kw})

        class Client:
            @contextlib.contextmanager
            def start_as_current_observation(self, **kw):
                rec.traces.append({"start": kw})
                yield Observation()

            def get_current_trace_id(self):
                return None

        s = Settings(groq_api_key="test", agent_pg_user="test", agent_pg_password="test",
                     checkpoint_postgres_uri="postgresql://test")
        mp.setattr(api, "settings", lambda: s)
        mp.setattr(agent, "settings", lambda: s)
        mp.setattr(llm, "settings", lambda: s)
        mp.setattr(agent.llm, "invoke", invoke)
        mp.setattr(agent.llm, "chat_model", lambda *a, **k: type(
            "M", (), {"with_structured_output": lambda *a, **k: None})())
        mp.setattr(agent, "_write", write)
        mp.setattr(agent, "data_context", ctx)
        mp.setattr(agent, "aresolve_place", area_lookup)
        mp.setattr(agent, "read_cypher", forbidden("read_cypher"))
        mp.setattr(agent, "_retrieve", forbidden("retrieval"))
        mp.setattr(postgres, "connection", connection)
        mp.setattr(postgres, "fetch", fetch)
        mp.setattr(places, "_get", backend)
        mp.setattr(forecast, "forecast_coverage", coverage)
        mp.setattr(forecast, "total_forecast", total)
        mp.setattr(answer_cache, "get_answer", forbidden("answer_cache.get_answer"))
        mp.setattr(answer_cache, "put_answer", put)
        mp.setattr(api, "_replay_cached", no_cache)
        mp.setattr(api, "_touch_thread", nothing)
        mp.setattr(api, "get_client", lambda: Client())
        mp.setattr(api, "propagate_attributes", lambda **_k: contextlib.nullcontext())
        mp.setattr(api, "CallbackHandler", BaseCallbackHandler)
        mp.setattr(resolve, "today_nyc", lambda: TODAY)
        mp.setattr(agent, "today_ny", lambda: TODAY)
        mp.setattr(api, "app_state", {
            "capacity": Capacity(4, 4, retry_after=13), "threads": ThreadLocks(2),
            "tasks": TaskRegistry(), "draining": False, "cp_pool": None,
            "graph": agent.build_graph(MemorySaver())})

    def mark(self):
        return (self.model_calls, self.writer_calls, len(self.sql), len(self.place_lookups),
                self.context_reads, len(self.forecast_reads), len(self.cache), len(self.traces))


@pytest.fixture
def rec(monkeypatch):
    return Rec(monkeypatch)


def _events(text: str) -> list[tuple[str, object]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = [ln for ln in block.split("\n") if not ln.startswith(":")]
        if not lines:
            continue
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads("\n".join(line[6:] for line in lines if line.startswith("data: ")))
        out.append((event, data))
    return out


async def ask(message: str, thread: str = "thread-safety01") -> list[tuple[str, object]]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                 base_url="http://t") as c:
        r = await asyncio.wait_for(c.post("/rag-api/chat", json={
            "message": message, "thread_id": thread}), timeout=10)
    assert r.status_code == 200, r.text
    return _events(r.text)


def text_of(events) -> str:
    return "".join(d for e, d in events if e == "token")


def done(events) -> dict:
    assert events[-1][0] == "done"
    return events[-1][1]


async def pending_of(thread: str = "thread-safety01") -> dict:
    graph = api.app_state["graph"]
    return (await graph.aget_state({"configurable": {"thread_id": thread}})).values.get(
        "safety_pending") or {}


@pytest.mark.parametrize("message", SAFETY_QUESTIONS)
async def test_safety_question_gets_the_limitation_with_zero_model_calls_and_no_query(
        rec, message):
    events = await ask(message)
    names = [e for e, _ in events]
    assert names[:2] == ["status", "guardrail"] and set(names[2:-1]) == {"token"}
    assert events[1][1] == {"rule": "personal_safety", "action": "limited"}
    assert done(events) == {"trace_id": None, "outcome": "clarify", "models": [],
                            "data_through": None, "route": "safety", "validation": "guardrail",
                            "llm_calls": 0}
    # no model, no SQL, no place lookup, no data context, no forecast, no cache, no trace
    assert rec.mark() == (0, 0, 0, 0, 0, 0, 0, 0)
    assert rec.area_lookups == []
    text = text_of(events)
    assert text == safety.notice(message, TODAY)[0]
    assert "cannot determine a safe time or an individual's risk" in text
    assert "not probabilities" in text and "foot traffic" in text
    assert "no hour-level forecast" in text
    assert not any(e in ("table", "query", "chart", "resolved", "error") for e in names)
    # only the open choice is kept with the conversation
    assert (await pending_of())["place"] == safety.extract_place(message)


async def test_production_question_word_for_word(rec):
    events = await ask(PRODUCTION)
    assert text_of(events) == EXPECTED_PRODUCTION_REPLY
    assert rec.mark() == (0, 0, 0, 0, 0, 0, 0, 0)


async def test_no_query_runs_until_the_historical_pattern_is_chosen(rec):
    await ask(PRODUCTION)
    assert rec.sql == [] and rec.place_lookups == []
    events = await ask("1")
    names = [e for e, _ in events]
    assert names.index("resolved") < names.index("table") < names.index("query") < \
        names.index("token") < names.index("chart") < names.index("done")
    d = done(events)
    assert d["route"] == "safety_pattern" and d["outcome"] == "answered"
    assert d["llm_calls"] == 0 and d["models"] == [] and d["validation"] == "code_built"
    assert rec.model_calls == 0 and rec.writer_calls == 0
    # exactly one query: the hourly pattern of the neighborhood that contains the landmark
    assert len(rec.sql) == 1
    sql, params = rec.sql[0]
    assert '"NTA_CODE" = %(area)s' in sql and "LATITUDE" not in sql
    assert params == {"area": "MN0101", "start": dt.date(2023, 10, 1),
                      "end": dt.date(2026, 10, 1), "dow": 0}
    resolved = dict(events)["resolved"]["places"][0]
    assert resolved == {"mentioned": FIDI["name"], "name": FIDI["name"],
                        "type": "neighborhood"}
    table = dict(events)["table"]
    assert table["columns"] == ["hour", "hour_of_day", "reported_complaints_total",
                                "average_reported_complaints_per_sunday"]
    assert table["rows"][5] == {"hour": 5, "hour_of_day": "05:00–05:59",
                                "reported_complaints_total": 4000,
                                "average_reported_complaints_per_sunday": round(4000 / 157, 2)}
    query = dict(events)["query"]
    assert "'MN0101'" in query["text"] and "40.71" not in query["text"]
    text = text_of(events)
    assert_historical_answer(text, dict(events)["chart"])
    assert "which contains One World Trade Center" in text
    assert "not the building or a radius around it" in text
    assert rec.forecast_reads == []  # choice 1 runs only the historical query
    # the pattern does not end the choice: the forecast can still be asked for
    assert (await pending_of())["place"] == "one trade center"
    # the trace of the turn holds the choice ("1") but never the answer
    assert all((t.get("update") or {}).get("output", {}).get("answer") is None
               for t in rec.traces)


def assert_historical_answer(text: str, chart: dict) -> None:
    for phrase in ("Dates: 2023-10-01 to 2026-09-30", "Weekday: Sundays.",
                   f"Comparable days: {SUNDAYS}.",
                   ("Analytical geography: the entire Financial District-Battery Park City "
                   "neighborhood"),
                   ("Numerator: reported complaints in the neighborhood on those days whose "
                   "recorded time falls in that hour"),
                   f"Denominator: the number of comparable days ({SUNDAYS}).",
                   "average number of reported complaints per Sunday",
                   f"Time coverage: {MIDNIGHT:,} of the {sum(COUNTS.values()) + MIDNIGHT:,}",
                   "have a time of exactly 00:00",
                   "not a measure of safety or personal risk",
                   ("The lowest historical average of reported complaints occurred during "
                   "05:00–05:59 in the available records (25.48 per Sunday, 4,000 in total). "
                   "This does not establish that the hour is safer."),
                   "Financial District-Battery Park City neighborhood",
                   "There is no hour-level forecast", "not probabilities", "foot traffic"):
        assert phrase in text, phrase
    title = chart["title"]
    assert title == "Historical reported complaints by hour"
    assert chart["encoding"]["y"]["title"] == "Average reported complaints per comparable day"
    assert chart["encoding"]["y"]["field"] == "average_reported_complaints_per_sunday"
    for surface in (text, title, json.dumps(chart)):
        low = surface.lower()
        for phrase in NEVER_IN_HISTORY:
            assert phrase not in low, (phrase, surface[:80])
        assert not safety.FORBIDDEN.search(surface)
    for word in ("crime", "risk", "safe"):
        assert word not in title.lower() and word not in chart["encoding"]["y"]["title"].lower()


async def test_choice_two_is_the_daily_forecast_for_the_neighborhood(rec):
    await ask(PRODUCTION)
    events = await ask("2")
    d = done(events)
    assert d["route"] == "safety_forecast" and d["llm_calls"] == 0
    assert rec.model_calls == 0 and rec.sql == []  # no historical query
    assert rec.forecast_reads == ["coverage", "total:MN0101"]
    text = text_of(events)
    assert "Daily forecast for the entire Financial District-Battery Park City neighborhood, which " \
           "contains One World Trade Center on Sunday 20 December 2026: 41.3 reported " \
           "complaints predicted for the whole day" in text
    assert "not an hour-level forecast, not a probability" in text
    assert dict(events)["table"]["columns"] == ["date", "area",
                                                "predicted_reported_complaints_whole_day"]


async def test_choice_three_is_official_information_without_any_lookup(rec):
    await ask(VICTIM)
    events = await ask("3")
    assert text_of(events) == safety.alerts_text("en")
    assert done(events)["route"] == "safety_alerts"
    assert rec.mark()[:6] == (0, 0, 0, 0, 0, 0)


async def test_conflicting_dates_are_asked_about_before_any_choice(rec):
    events = await ask("safe time to visit one trade center tomorrow 25 december 2026?")
    text = text_of(events)
    assert "You wrote “tomorrow” (Sunday 20 December 2026) and 25 december 2026 (Friday 25 " \
           "December 2026), which are different days. Which date do you mean?" in text
    assert "Reply with its number" not in text
    assert "cannot determine a safe time" in text  # the limitation still comes first
    assert (await pending_of())["candidates"] == ["2026-12-20", "2026-12-25"]
    # a number before the date is settled: the date is asked again, nothing runs
    again = await ask("1")
    assert text_of(again) == ("Which date do you mean: Sunday 20 December 2026 or Friday 25 "
                              "December 2026?")
    assert rec.sql == [] and rec.place_lookups == []
    settled = await ask("25 December")
    assert text_of(settled).startswith("Friday 25 December 2026.\n\nIf it helps")
    assert "on past Fridays" in text_of(settled)
    p = await pending_of()
    assert p["day"] == "2026-12-25" and p["weekday"] == 4 and p["candidates"] == []
    assert rec.mark()[:6] == (0, 0, 0, 0, 0, 0)


async def test_a_new_question_after_the_limitation_goes_to_the_planner_and_closes_the_choice(
        rec):
    await ask(VICTIM)
    rec.allow_writer = True
    rec.planner.append({"standalone_question": "hello there, what can you do?", "intent":
                        "greeting"})
    events = await ask("hello there, what can you do?")
    assert done(events)["route"] == "none" and rec.model_calls == 1
    assert rec.writer_calls == 0  # a greeting is written by code
    assert await pending_of() == {}
    # "1" is now an ordinary message again (the planner gets it)
    rec.planner.append({"standalone_question": "1", "intent": "greeting"})
    events = await ask("1")
    assert done(events)["route"] == "none" and rec.model_calls == 2 and rec.sql == []


@pytest.mark.parametrize("message", HISTORICAL_QUESTIONS)
@pytest.mark.parametrize("intent", ["visit", "data"])
async def test_direct_historical_question_is_a_labelled_average(rec, message, intent):
    rec.planner.append({"standalone_question": message, "intent": intent,
                        "buildings": ["One World Trade Center"], "places": []})
    events = await ask(message)
    d = done(events)
    assert d["route"] == "pattern" and d["outcome"] == "answered"
    assert d["llm_calls"] == 1 and rec.model_calls == 1  # the planner only
    assert rec.writer_calls == 0 and d["validation"] == "code_built"
    assert len(rec.sql) == 1 and rec.sql[0][1]["dow"] == 0 and rec.sql[0][1]["area"] == "MN0101"
    assert_historical_answer(text_of(events), dict(events)["chart"])
    assert "cache" not in d["models"] and "put" not in rec.cache  # code-built: not cached


async def test_planner_routed_visit_without_safety_words_still_gets_the_limitation(rec):
    """Wording the code rule does not know, planned as a visit: the fixed limitation (one
    planner call, no answer model, no query), and its choice works the same way."""
    message = "When should I go to One World Trade Center tomorrow?"
    assert not safety.personal_safety_request(message)
    rec.planner.append({"standalone_question": message, "intent": "visit",
                        "buildings": ["One World Trade Center"], "places": []})
    events = await ask(message)
    d = done(events)
    assert d["route"] == "safety" and d["outcome"] == "clarify" and d["llm_calls"] == 1
    assert rec.writer_calls == 0 and rec.sql == []
    text = text_of(events)
    assert text == safety.notice(message, TODAY, place="One World Trade Center")[0]
    assert not any(e in ("table", "chart", "query") for e, _ in events)
    events = await ask("1")
    assert done(events)["route"] == "safety_pattern" and rec.model_calls == 1


MODEL_STATES = {
    "rate_limited": llm.RateLimited("every model is rate limited", retry_after=60),
    "planner_schema_failure": llm.StructuredOutputFailed(["main", "fallback"],
                                                         "json_validate_failed"),
    "provider_error": RuntimeError("provider down"),
}


@pytest.mark.parametrize("state", sorted(MODEL_STATES))
@pytest.mark.parametrize("message", SAFETY_QUESTIONS)
async def test_limitation_survives_every_model_failure(rec, state, message):
    rec.planner_fails = MODEL_STATES[state]
    events = await ask(message)
    assert done(events)["outcome"] == "clarify" and rec.model_calls == 0
    assert "cannot determine a safe time" in text_of(events)
    events = await ask("1")  # the chosen pattern needs no model either
    assert done(events)["route"] == "safety_pattern" and rec.model_calls == 0


async def test_answer_writer_failure_or_data_only_cannot_remove_the_limitation(rec,
                                                                               monkeypatch):
    async def invalid(*_a, **_k):
        return "", {}, {"status": "data_only", "problems": ["unbound"]}

    monkeypatch.setattr(agent, "validated_answer", invalid)
    events = await ask(SAFEST_HOUR)
    assert "cannot determine a safe time" in text_of(events)
    rec.planner.append({"standalone_question": LEAST_CRIME, "intent": "visit",
                        "buildings": ["One World Trade Center"], "places": []})
    events = await ask(LEAST_CRIME, thread="thread-safety02")
    assert done(events)["validation"] == "code_built"
    assert "This does not establish that the hour is safer." in text_of(events)


async def test_limitation_works_at_capacity_and_refuses_a_busy_conversation(rec):
    state = api.app_state
    state["capacity"].active = state["capacity"].max_active  # an ordinary question gets 503
    events = await ask(SAFEST_HOUR)
    assert done(events)["outcome"] == "clarify"
    state["threads"].reserve("thread-busy0001")
    state["threads"].reserve("thread-busy0001")  # two turns already pending
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                 base_url="http://t") as c:
        r = await c.post("/rag-api/chat", json={"message": SAFEST_HOUR,
                                                "thread_id": "thread-busy0001"})
    assert r.status_code == 429 and r.headers["retry-after"]


async def test_logs_carry_no_question_place_sql_or_values(rec, caplog):
    caplog.set_level(logging.DEBUG)
    rec.planner += [{"standalone_question": q, "intent": "visit",
                     "buildings": ["One World Trade Center"], "places": []}
                    for q in HISTORICAL_QUESTIONS]
    for i, q in enumerate(SAFETY_QUESTIONS):
        await ask(q, thread=f"thread-logs{i:04d}")
        await ask("1", thread=f"thread-logs{i:04d}")
        await ask("2", thread=f"thread-logs{i:04d}")
    for i, q in enumerate(HISTORICAL_QUESTIONS):
        await ask(q, thread=f"thread-hist{i:04d}")
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert logged  # turns are logged (outcome, route, timings)
    for secret in [*SAFETY_QUESTIONS, *HISTORICAL_QUESTIONS, "trade center", "Trade Center",
                   "40.71", "-74.01", "SELECT", "crime_incidents", "NTA_CODE", "MN0101",
                   "Financial District", "4,000", "4000", "6231", "25.48", "41.3",
                   "2026-12-20"]:
        assert secret.lower() not in logged.lower(), secret


async def test_historical_text_never_reads_as_safety_advice_for_any_shape():
    shapes = [({h: 0 for h in range(24)}, 157, 6), ({h: 5 for h in range(24)}, 52, 2),
              ({h: (h * 7919) % 13 for h in range(24)}, 1096, None), (COUNTS, 157, 6)]
    for counts, n, weekday in shapes:
        columns, rows = safety.pattern_rows(counts, n, weekday)
        p = {"area_name": "Harlem (North)", "area_kind": "neighborhood", "landmark": None,
             "weekday": weekday, "start": "2023-10-01", "end": "2026-09-30", "n_days": n,
             "years": 3, "data_through": "2026-09-30", "rows": rows}
        text = safety.pattern_text(p)
        assert not safety.FORBIDDEN.search(text)
        assert "reported complaints" in text and f"{n:,}" in text
        assert columns[-1].startswith("average_reported_complaints_per_")
        assert "crimes" not in " ".join(columns)


async def test_comparable_days_are_counted_exactly():
    start, end = dt.date(2023, 10, 1), dt.date(2026, 10, 1)
    for weekday in range(7):
        expected = sum(1 for i in range((end - start).days)
                       if (start + dt.timedelta(days=i)).weekday() == weekday)
        assert safety.comparable_days(start, end, weekday) == expected
    assert safety.comparable_days(start, end, None) == 1096
    assert safety.comparable_days(start, end, 6) == SUNDAYS


# ── the real SQL on a scratch PostgreSQL ──

DSN = os.environ.get("RAG_TEST_PG_DSN")


@pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
async def test_pattern_sql_on_postgres_counts_hours_weekday_window_and_midnight_apart():
    import psycopg

    area = {"area_type": "neighborhood", "id": "MN0101", "name": FIDI["name"]}
    start, end = dt.date(2023, 10, 1), dt.date(2026, 10, 1)
    rows = [
        ("2023-10-01 05:30", "MN0101"),  # Sunday, first day of the window: counted
        ("2023-10-01 05:59:59", "MN0101"),
        ("2026-09-27 16:00", "MN0101"),  # Sunday, last Sunday of the window
        ("2026-09-27 00:00:00", "MN0101"),  # exactly 00:00 (midnight or unknown): apart, -1
        ("2026-09-27 00:00:01", "MN0101"),  # a real time in the first hour: counted
        ("2023-09-24 05:00", "MN0101"),  # Sunday before the window
        ("2026-10-04 05:00", "MN0101"),  # Sunday after the window (end is exclusive)
        ("2026-09-26 05:00", "MN0101"),  # Saturday
        ("2025-01-05 05:00", "MN0102"),  # another neighborhood
    ]
    sql, params = places.pattern_query(area, 6, start, end)
    sql_all, params_all = places.pattern_query(area, None, start, end)
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA IF EXISTS safety_pattern_test CASCADE")
        await conn.execute("CREATE SCHEMA safety_pattern_test")
        await conn.execute("SET search_path TO safety_pattern_test")
        await conn.execute('CREATE TABLE crime_incidents ("INCIDENT_DATE" timestamp, '
                           '"NTA_CODE" text)')
        for ts, nta in rows:
            await conn.execute('INSERT INTO crime_incidents VALUES (%s, %s)', (ts, nta))
        try:
            got = {h: n for h, n in await (await conn.execute(sql, params)).fetchall()}
            every = {h: n for h, n in await (await conn.execute(sql_all, params_all)).fetchall()}
        finally:
            await conn.execute("DROP SCHEMA safety_pattern_test CASCADE")
    assert got == {-1: 1, 0: 1, 5: 2, 16: 1}
    assert every == {-1: 1, 0: 1, 5: 3, 16: 1}  # + the Saturday
    got.pop(-1)
    _, out = safety.pattern_rows(got, safety.comparable_days(start, end, 6), 6)
    assert out[5]["average_reported_complaints_per_sunday"] == round(2 / 157, 2)
    assert out[5]["reported_complaints_total"] == 2 and out[3]["reported_complaints_total"] == 0


async def test_compiled_sql_does_not_depend_on_this_change():
    """Unrelated historical questions compile without the safety module: the compiler module
    does not import it, so their SQL cannot change with it."""
    import inspect

    from nyc_crime_rag import compiler

    assert "safety" not in compiler.__dict__
    assert not re.search(r"\bsafety\b", inspect.getsource(compiler).split('"""', 2)[2])
