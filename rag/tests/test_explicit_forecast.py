"""Explicit forecast requests, structured-output recovery and the code-built forecast answer.

Reproduces the production turns of 2026-12-19 (fakes only: model provider, place lookup,
forecast tables and ledger; synthetic rows; no network, no Groq):
  1. the compound question failed with the generic error: the planner's structured output was
     refused (Groq 400 json_validate_failed) and `_with_models` let it escape without trying
     the fallback model;
  2. the simple question was answered, but both written summaries failed validation
     (invalid_claim + unbound_number, then unbound_number), so the data-only answer was shown;
  3. that data-only answer wrote five of the seven rows and said "see the table".

Numbers in the test names follow the regression list in the PR description.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import math
import re
from types import SimpleNamespace

import groq
import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from test_quant_forecast_conversations import EXACT, QuantChat, model_rows

from nyc_crime_rag import (
    agent,
    api,
    evidence,
    forecast_answer,
    forecast_slots,
    llm,
    observability,
    quant,
    resolve,
)
from nyc_crime_rag.knowledge.lookup import direct_reference, direct_references_in

# The two production questions, word for word.
COMPOUND = (
    "Using the currently deployed model, forecast daily robbery complaints for the 75th Precinct "
    "from December 20 through December 26, 2026. For each date, show the point forecast and its "
    "80% likely range, along with the training-data cutoff and forecast horizon. Do not add the "
    "daily lower or upper bounds into a weekly interval. Clearly state that these are expected "
    "complaint counts—not crime probabilities, personal-risk estimates, or safety ratings.")
SIMPLE = "Forecast robbery complaints for the 75th Precinct from December 20 to December 26, 2026."
TODAY = dt.date(2026, 12, 19)  # the production day
DATES = [dt.date(2026, 12, 20) + dt.timedelta(days=i) for i in range(7)]
CUTOFF = dt.date(2026, 9, 30)
ROBBERY_75 = {"intent": "forecast", "crime_types": ["Robbery"], "places": ["75th Precinct"]}
MAIN, FALLBACK = "openai/gpt-oss-120b", "openai/gpt-oss-20b"
# A marker standing in for a provider's failed generation: it must never reach a log or event.
FAILED_GENERATION = "SYNTHETIC-FAILED-GENERATION-7f3a"
PROVIDER_MESSAGE = "Generated JSON does not match the expected schema"

# The real model layer, saved before the Chat fixture replaces it with fakes.
REAL_INVOKE, REAL_CHAT_MODEL = llm.invoke, llm.chat_model


@pytest.fixture
def chat(monkeypatch):
    c = QuantChat(monkeypatch)
    monkeypatch.setattr(agent, "today_ny", lambda: TODAY)
    monkeypatch.setattr(resolve, "today_nyc", lambda: TODAY)
    return c


async def turn(chat, message, planner=None, thread="t-1"):
    """One turn; returns (final state, the text streamed to the page, its turn metrics)."""
    tm = observability.TurnMetrics()
    observability.current.set(tm)
    n = len(chat.events)
    out = await chat.say(message, planner, thread=thread)
    streamed = "".join(d for e, d in chat.events[n:] if e == "token")
    return out, streamed, tm


def provider_error(cls, status: int, code: str | None):
    body = {"error": {"message": PROVIDER_MESSAGE, "type": "invalid_request_error",
                      **({"code": code} if code else {}),
                      "failed_generation": FAILED_GENERATION}}
    resp = httpx.Response(status, json=body,
                          request=httpx.Request("POST", "https://api.groq.test/v1/chat"))
    return cls(f"Error code: {status} - {body}", response=resp, body=body)


def schema_failure():
    return provider_error(groq.BadRequestError, 400, "json_validate_failed")


def real_models(monkeypatch, behaviour: dict, plan: dict | None = None):
    """The real llm.invoke/_with_models over fake provider calls: behaviour[model] is an
    exception to raise, or absent to return `plan` as the planner's structured output."""
    calls: list[str] = []

    class Runnable:
        def __init__(self, name):
            self.name = name

        async def ainvoke(self, messages, config=None):
            calls.append(self.name)
            if self.name in behaviour:
                raise behaviour[self.name]()
            return agent.Plan(**({"places": [], "crime_types": []} | (plan or {})))

    monkeypatch.setattr(llm, "invoke", REAL_INVOKE)
    monkeypatch.setattr(llm, "chat_model", REAL_CHAT_MODEL)
    monkeypatch.setattr(llm, "settings", lambda: SimpleNamespace(
        groq_model=MAIN, groq_fallback_models=[FALLBACK], rate_limit_max_wait_s=0.0))
    monkeypatch.setattr(llm.Model, "build", lambda self, name: Runnable(name))
    llm._busy_until.clear()
    return calls


def bullet_rows(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if re.match(r"- \d{4}-\d{2}-\d{2} \(", ln)]


# ── 1-8: both production questions answered, completely ──


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_01_02_production_questions_are_answered(chat, message):
    out, streamed, tm = await turn(chat, message)
    assert out["outcome"] == "answered"
    assert out["validation"]["status"] == "code_built"
    assert chat.planned == 0 and chat.answered == 0  # no planner, no answer model
    assert streamed == out["answer"]
    assert "could not be verified" not in streamed and "see the table" not in streamed
    assert tm.llm_calls == 0 and tm.facts["planner"] == "deterministic"


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_03_04_seven_dates_and_ordered_bounds(chat, message):
    out, _, _ = await turn(chat, message)
    assert [r["date"] for r in out["rows"]] == [d.isoformat() for d in DATES]
    assert chat.queried == [("by_type", "75th Precinct", ("Robbery",), DATES[0], DATES[-1])]
    for r in out["rows"]:
        assert r["low"] <= r["predicted"] <= r["high"]
        assert r["crime_type"] == "Robbery" and r["area"] == "75th Precinct"


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_05_cutoff_and_horizon_come_from_the_rows(chat, message):
    out, text, _ = await turn(chat, message)
    assert {e["cutoff"] for e in out["forecast_exact"]} == {CUTOFF.isoformat()}
    horizons = [(d - CUTOFF).days for d in DATES]  # 81 .. 87
    assert "Training-data cutoff: 2026-09-30" in text
    assert f"Forecast horizon: {horizons[0]} to {horizons[-1]} days after the training-data " \
           "cutoff." in text


@pytest.mark.asyncio
async def test_05b_a_different_cutoff_changes_the_text_and_none_is_not_invented(chat, monkeypatch):
    async def by_type(area_, types, start, end):
        rows = model_rows(start, end)
        for i, r in enumerate(rows):
            r["issued_cutoff"] = dt.date(2026, 10, 31) if i < 4 else None
        return ["date", "crime_type", "predicted", "low", "high", "predicted_exact",
                "issued_cutoff"], rows, False
    monkeypatch.setattr(agent.forecast, "crime_type_forecast", by_type)
    _, text, _ = await turn(chat, SIMPLE)
    assert "Training-data cutoff: 2026-10-31" in text and "2026-09-30" not in text
    assert "Not available for 3 of the 7 rows." in text
    assert "Forecast horizon: 50 to 53 days after the training-data cutoff." in text

    async def no_cutoff(area_, types, start, end):
        rows = [{k: v for k, v in r.items() if k != "issued_cutoff"}
                for r in model_rows(start, end)]
        return ["date", "crime_type", "predicted", "low", "high", "predicted_exact"], rows, False
    monkeypatch.setattr(agent.forecast, "crime_type_forecast", no_cutoff)
    _, text, _ = await turn(chat, SIMPLE, thread="t-2")
    assert "Training-data cutoff and forecast horizon: not available" in text
    assert "horizon:" not in text.replace("forecast horizon: not", "")


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_06_16_every_row_is_written_out(chat, message):
    out, text, _ = await turn(chat, message)
    lines = bullet_rows(text)
    assert len(lines) == 7  # all seven, not five and "see the table"
    for line, r in zip(lines, out["rows"], strict=True):
        assert line.startswith(f"- {r['date']} (")
        assert f"{r['predicted']:.1f} expected (likely range {r['low']:.1f} to " \
               f"{r['high']:.1f})" in line


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_07_bounds_are_never_summed(chat, message):
    out, text, _ = await turn(chat, message)
    lows = [r["low"] for r in out["rows"]]
    highs = [r["high"] for r in out["rows"]]
    exact_lows, exact_highs = [v - 1.0 for v in EXACT], [v + 1.5 for v in EXACT]
    for total in (sum(lows), sum(highs), math.fsum(exact_lows), math.fsum(exact_highs)):
        for shown in (f"{total:.1f}", f"{total:.2f}"):
            assert shown not in text, shown
    assert forecast_answer.MULTI_DAY_TEXT in text
    assert not out.get("derived")  # nothing was aggregated
    if message is COMPOUND:  # it asked about a weekly interval: the fixed statement
        assert quant.WEEKLY_INTERVAL_TEXT in text
        assert out["parts"]["weekly_interval"] == "unavailable_by_design"


@pytest.mark.parametrize("message", [COMPOUND, SIMPLE], ids=["compound", "simple"])
@pytest.mark.asyncio
async def test_08_no_probability_risk_or_safety_claim(chat, message):
    _, text, _ = await turn(chat, message)
    for rx, why in evidence._UNSUPPORTED:
        assert not rx.search(text), why
    assert not re.search(r"\b(safe|safer|safest|unsafe|dangerous|probability of|chances? of|"
                         r"likely to be a victim|your risk)\b", text, re.IGNORECASE)
    assert forecast_answer.MEANING_TEXT in text


@pytest.mark.asyncio
async def test_08b_the_compound_lineage_part_quotes_the_ledger_only(chat):
    out, text, _ = await turn(chat, COMPOUND)
    assert out["parts"]["lineage"] == "recorded"
    assert "Model name: studio_precinct_lightgbm" in text  # from the fake ledger rows
    chat.ledger = "empty"
    out, text, _ = await turn(chat, COMPOUND, thread="t-2")
    assert out["parts"]["lineage"] == "not_recorded"
    assert "studio_precinct_lightgbm" not in text and quant.NOT_RECORDED in text


# ── 9, 10, 17: what is planned by code and what is not ──


async def lookup(name):
    """Numbered references only, as the real lookup's direct path resolves them."""
    hit = direct_reference(name)
    if not hit:
        return {"primary": None}
    label, _q, params = hit
    ident = params.get("id") or params.get("name")
    return {"primary": {"area_type": {"Precinct": "precinct", "CouncilDistrict":
                                      "council_district", "Neighborhood": "neighborhood",
                                      "Borough": "borough"}[label],
                        "label": label, "id": str(ident), "name": f"{label} {ident}"},
            "candidates": []}


EXPLICIT = [
    (COMPOUND, "Robbery", "precinct", "75", DATES[0], DATES[-1]),
    (SIMPLE, "Robbery", "precinct", "75", DATES[0], DATES[-1]),
    ("Robbery forecast for precinct 75 on December 21, 2026.", "Robbery", "precinct", "75",
     dt.date(2026, 12, 21), dt.date(2026, 12, 21)),
    ("Predict burglaries in council district 33 from Dec 20 to Dec 22", "Burglary",
     "council_district", "33", dt.date(2026, 12, 20), dt.date(2026, 12, 22)),
    ("Forecast violent crime for BK0101 2026-12-20 to 2026-12-23", "Violent", "neighborhood",
     "BK0101", dt.date(2026, 12, 20), dt.date(2026, 12, 23)),
    ("How many robberies are forecast for the 75th Precinct on December 24?", "Robbery",
     "precinct", "75", dt.date(2026, 12, 24), dt.date(2026, 12, 24)),
]


@pytest.mark.parametrize("message,ctype,atype,aid,start,end", EXPLICIT)
@pytest.mark.asyncio
async def test_09_explicit_requests_are_read_by_code(message, ctype, atype, aid, start, end):
    got = await forecast_slots.explicit_request(message, TODAY, lookup)
    assert got is not None
    assert got.crime_type == ctype
    assert (got.place["primary"]["area_type"], got.place["primary"]["id"]) == (atype, aid)
    assert (got.window.start, got.window.end) == (start, end)


NOT_EXPLICIT = [
    "Forecast robbery in Brooklyn from December 20 to December 26, 2026.",   # borough name
    "Forecast robbery in Bushwick from December 20 to December 26, 2026.",   # a name
    "Forecast robbery for the 75th Precinct and Bushwick from Dec 20 to Dec 26",
    "Forecast robbery in Bushwick and the 75th Precinct from Dec 20 to Dec 26",
    "Forecast robbery near Prospect Park in the 75th Precinct from Dec 20 to Dec 26",
    "Compare robbery forecasts for the 75th and 81st Precincts from Dec 20 to Dec 26",
    "Forecast robbery for the 75th Precinct and the 81st Precinct from Dec 20 to Dec 26",
    "Forecast robbery for the 75th Precinct next week",                    # not a calendar date
    "Forecast robbery for the 75th Precinct",                              # no period
    "Forecast robbery and burglary for the 75th Precinct from Dec 20 to Dec 26",  # two types
    "Forecast crime for the 75th Precinct from Dec 20 to Dec 26",          # no crime type
    "Forecast total complaints for the 75th Precinct from Dec 20 to Dec 26",
    "Forecast murders in the 75th Precinct from Dec 20 to Dec 26",         # not forecast
    "Forecast robbery for the 75th Precinct from December 1 to December 5, 2026",  # past
    "Forecast robbery citywide from Dec 20 to Dec 26",
    "Forecast shootings in the 75th Precinct from Dec 20 to Dec 26",
    "Which precinct will have the most robberies from Dec 20 to Dec 26?",
    "Pronóstico de robos para la comisaría 75 del 20 al 26 de diciembre",  # Spanish
    "Forecast robbery for the 75th Precinct from Dec 20 to Dec 26 and in March 2027",
    "Forecast robbery rates per 100,000 residents for the 75th Precinct Dec 20 to Dec 26",
    "Forecast robbery for the 999th Precinct from Dec 20 to Dec 26",       # no such area
]


@pytest.mark.parametrize("message", NOT_EXPLICIT)
@pytest.mark.asyncio
async def test_10_ambiguous_or_incomplete_requests_go_to_the_planner(message):
    async def none_for_999(name):
        return {"primary": None} if "999" in name else await lookup(name)
    assert await forecast_slots.explicit_request(message, TODAY, none_for_999) is None


HISTORICAL = [
    "How many robberies were there in total last month?",
    "What was the total number of robberies in the 75th Precinct last month?",
    "What was the average daily number of robberies in the 75th Precinct last year?",
    "Total robberies in the 75th Precinct from December 1 to December 7, 2026",
    "Robbery forecast versus actual counts for the 75th Precinct in November 2026",
]


@pytest.mark.parametrize("message", HISTORICAL)
@pytest.mark.asyncio
async def test_17_historical_questions_stay_historical(chat, message):
    assert await forecast_slots.explicit_request(message, TODAY, lookup) is None
    out, _, tm = await turn(chat, message, {"intent": "data", "crime_types": ["Robbery"]})
    assert chat.planned == 1 and tm.facts["planner"] == "model"
    assert out["plan"]["intent"] == "data" and chat.queried == []


@pytest.mark.asyncio
async def test_10b_unsupported_type_keeps_the_responsible_clarification(chat):
    msg = "Forecast murders in the 75th Precinct from December 20 to December 26, 2026."
    out, text, _ = await turn(chat, msg, {"intent": "forecast", "crime_types": ["Murder"],
                                          "places": ["75th Precinct"]})
    assert chat.planned == 1 and out["outcome"] == "clarify" and chat.queried == []
    assert out["forecast_slots"]["reason"] == forecast_slots.UNSUPPORTED_CRIME_TYPE
    assert "Violent" in text  # murder is counted in the violent-crime forecast


@pytest.mark.asyncio
async def test_10c_spanish_keeps_the_planner_and_is_written_by_code_in_spanish(chat):
    msg = "Pronóstico de robos para el 75th Precinct del 20 al 26 de diciembre de 2026"
    out, _, _ = await turn(chat, msg, ROBBERY_75)
    assert chat.planned == 1 and out["validation"]["status"] == "code_built" and chat.answered == 0
    assert out["answer"].startswith("Pronóstico de denuncias de Robbery") and "2026-12-20 a 2026-12-26" in out["answer"]
    assert forecast_answer.ES["meaning"] in out["answer"] and "expected" not in out["answer"]


def test_10d_numbered_references_inside_a_sentence():
    found = [m.group(0) for m in direct_references_in(
        "the 75th Precinct, precinct 81, council district 33, BK0101; district 4; Manhattan "
        "Beach; Queens Village")]
    assert found == ["the 75th Precinct", "precinct 81", "council district 33", "BK0101"]


@pytest.mark.asyncio
async def test_09b_follow_ups_and_slot_replies_after_an_explicit_request(chat):
    await turn(chat, COMPOUND)
    out, text, _ = await turn(chat, "Using those seven point forecasts, calculate their total "
                                    "and daily mean. Do not add the lower or upper bounds.")
    assert chat.planned == 0 and out["outcome"] == "answered"
    assert chat.queried == [("by_type", "75th Precinct", ("Robbery",), DATES[0], DATES[-1])]
    assert {d["operation"] for d in out["derived"]} == {"total", "mean"}
    assert f"{math.fsum(EXACT):.2f}" in text
    out, _, _ = await turn(chat, "what about burglary")  # a slot reply: only the type changes
    assert chat.planned == 0
    assert chat.queried == [("by_type", "75th Precinct", ("Burglary",), DATES[0], DATES[-1])]


@pytest.mark.asyncio
async def test_09c_a_default_period_is_disclosed_by_the_code_built_answer(chat):
    out, text, _ = await turn(chat, "Forecast robberies in the 75th Precinct", ROBBERY_75)
    assert chat.planned == 1 and out["validation"]["status"] == "code_built"
    assert "(default: the next 7 days; no period was named)" in text
    assert out["forecast_slots"]["period_source"] == forecast_slots.PERIOD_DEFAULT


# ── 11-13: structured-output recovery ──


@pytest.mark.asyncio
async def test_11_schema_failure_moves_to_the_fallback_once(chat, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    calls = real_models(monkeypatch, {MAIN: schema_failure}, ROBBERY_75 | {
        "standalone_question": "Forecast robberies in the 75th Precinct next week"})
    used: list[str] = []
    llm.models_used.set(used)
    out, _, tm = await turn(chat, "Forecast robberies in the 75th Precinct next week")
    assert out["outcome"] == "answered" and calls == [MAIN, FALLBACK]
    assert used == [FALLBACK] and tm.llm_calls == 1
    assert llm._busy_until == {}  # a schema failure is not a capacity problem
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert (f"category=structured_output class=BadRequestError code=json_validate_failed "
            f"model={MAIN} at=agent.py:plan_node") in logged


@pytest.mark.asyncio
async def test_12_both_models_fail_a_controlled_error_then_done(chat, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    events = await api_turn(chat, monkeypatch, "Forecast robberies in the 75th Precinct next week",
                            {MAIN: schema_failure, FALLBACK: schema_failure})
    # (the graph's own progress events go to the Chat fixture's recorder, not this channel)
    assert [e["event"] for e in events] == ["error", "done"]
    assert events[0]["data"] == {"message": api.PLANNING_ERROR_MESSAGE,
                                 "outcome": "planning_error"}
    assert events[1]["data"]["outcome"] == "planning_error"
    assert events[1]["data"]["parts"] == {} and events[1]["data"]["llm_calls"] == 0
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "chat turn failed: planning_error (structured_output json_validate_failed on 2 " \
           "model(s)" in logged
    assert logged.count("category=structured_output") == 2


@pytest.mark.parametrize("cls,status,code", [
    (groq.AuthenticationError, 401, "invalid_api_key"),
    (groq.PermissionDeniedError, 403, "permission_denied"),
    (groq.BadRequestError, 400, "context_length_exceeded"),
    (groq.BadRequestError, 400, None),
    (groq.NotFoundError, 404, "model_not_found"),
])
@pytest.mark.asyncio
async def test_13_other_provider_errors_are_not_retried(monkeypatch, cls, status, code):
    exc = provider_error(cls, status, code)
    assert not llm.is_schema_failure(exc)
    calls = real_models(monkeypatch, {MAIN: lambda: exc})
    with pytest.raises(cls):
        await llm.invoke(llm.chat_model(), [])
    assert calls == [MAIN]  # the fallback is not tried


def test_13b_classification():
    assert llm.is_schema_failure(schema_failure())
    assert llm.provider_code(schema_failure()) == "json_validate_failed"
    assert llm.is_schema_failure(OutputParserException("bad json"))
    assert llm.provider_code(OutputParserException("bad json")) == "output_parser"
    rate = provider_error(groq.RateLimitError, 429, "rate_limit_exceeded")
    assert not llm.is_schema_failure(rate)
    weird = provider_error(groq.BadRequestError, 400, "json_validate_failed; DROP TABLE x")
    assert llm.provider_code(weird) == "unknown" and not llm.is_schema_failure(weird)


@pytest.mark.asyncio
async def test_13c_fallback_busy_means_one_schema_attempt(monkeypatch):
    calls = real_models(monkeypatch, {MAIN: schema_failure})
    llm._busy_until[FALLBACK] = 1e12
    with pytest.raises(llm.StructuredOutputFailed) as err:
        await llm.invoke(llm.chat_model(), [])
    assert calls == [MAIN] and err.value.models == [MAIN]
    assert err.value.__cause__ is None and err.value.__suppress_context__


@pytest.mark.asyncio
async def test_13d_rate_limits_are_unchanged(monkeypatch):
    def limited():
        e = provider_error(groq.RateLimitError, 429, "rate_limit_exceeded")
        e.response.headers["retry-after"] = "600"
        return e
    calls = real_models(monkeypatch, {MAIN: limited, FALLBACK: limited})
    with pytest.raises(llm.RateLimited):
        await llm.invoke(llm.chat_model(), [])
    assert calls == [MAIN, FALLBACK] and set(llm._busy_until) == {MAIN, FALLBACK}


# ── 14, 15: a failed turn commits nothing and logs nothing sensitive ──


@pytest.mark.asyncio
async def test_14_a_planning_failure_leaves_the_conversation_unchanged(chat, monkeypatch):
    await turn(chat, COMPOUND)  # a successful turn first
    cfg = {"configurable": {"thread_id": "t-1"}}

    def snapshot(values):
        return json.dumps({k: v for k, v in values.items() if k != "message"},
                          default=str, sort_keys=True)
    before = snapshot((await chat.graph.aget_state(cfg)).values)
    events = await api_turn(chat, monkeypatch, "And what about the week after, with the trend?",
                            {MAIN: schema_failure, FALLBACK: schema_failure})
    assert events[-1]["event"] == "done" and events[-1]["data"]["outcome"] == "planning_error"
    assert snapshot((await chat.graph.aget_state(cfg)).values) == before
    # the stored forecast is still usable
    monkeypatch.setattr(llm, "invoke", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    out, _, _ = await turn(chat, "Using those seven point forecasts, calculate their total.")
    assert out["outcome"] == "answered" and out["derived"][0]["value"] == math.fsum(EXACT)


@pytest.mark.asyncio
async def test_15_logs_carry_no_question_answer_output_or_values(chat, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    await turn(chat, COMPOUND)
    await turn(chat, SIMPLE, thread="t-2")
    await api_turn(chat, monkeypatch, "Forecast robberies in the 75th Precinct next week",
                   {MAIN: schema_failure, FALLBACK: schema_failure}, thread="t-3")
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert logged  # something was logged
    forbidden = ["75th", "Precinct", "obbery", "December", "2026-12-2", "2026-09-30",
                 FAILED_GENERATION, PROVIDER_MESSAGE, "failed_generation", "SELECT",
                 "likely range", "expected", "Forecast of", *[f"{v:.1f}" for v in EXACT]]
    # How long a step took is a number too, and by chance one of the forecast's ("ms": 2.5).
    timed = re.compile(r'("(?:\w+_)?ms": )\d+(?:\.\d+)?')
    assert "2.5" in timed.sub(r"\1", '"ms": 2.5, "predicted": 2.5') and "2.5" not in timed.sub(r"\1", '"ms": 2.5, "total_ms": 12.5')
    untimed = timed.sub(r"\1", logged)
    for s in forbidden:
        assert s not in untimed, s
    assert not any(r.exc_info for r in caplog.records)


# ── the code-built answer on its own ──


def ev_for(rows, columns, **kw) -> evidence.Evidence:
    sem = {"columns": {c: {"kind": "dimension" if c in ("area", "date", "crime_type")
                           else "non_additive" if c in ("low", "high") else "additive"}
                       for c in columns}}
    return evidence.Evidence(question="Forecast", intent="forecast", dataset="forecast",
                             query="forecast source=x", columns=columns, rows=rows,
                             row_count=len(rows), semantics=sem,
                             period_source="user_explicit", **kw)


def check(built) -> list[str]:
    return evidence.validate_answer(built.text, built.evidence, built.claims)[0]


def test_compose_without_a_range_or_a_cutoff():
    cols = ["area", "date", "crime_type", "predicted"]
    rows = [{"area": "Queens", "date": f"2026-12-{20 + i}", "crime_type": "Robbery",
             "predicted": 10.0 + i} for i in range(3)]
    built = forecast_answer.compose(ev_for(rows, cols), [{} for _ in rows], [])
    assert check(built) == []
    assert forecast_answer.NO_RANGE_TEXT in built.text and "(likely range" not in built.text
    assert "Training-data cutoff and forecast horizon: not available" in built.text
    assert forecast_answer.INTERVAL_TEXT not in built.evidence.caveats  # no bounds, no 80%


def test_compose_shows_a_zero_forecast_as_zero():
    cols = ["area", "date", "crime_type", "predicted", "low", "high"]
    rows = [{"area": "75th Precinct", "date": "2026-12-20", "crime_type": "Burglary",
             "predicted": 0.0, "low": 0.0, "high": 0.0},
            {"area": "75th Precinct", "date": "2026-12-21", "crime_type": "Burglary",
             "predicted": 1.2, "low": 0.4, "high": 2.0}]
    built = forecast_answer.compose(ev_for(rows, cols),
                                    [{"cutoff": "2026-09-30"}] * 2, [])
    assert check(built) == []
    assert "- 2026-12-20 (Sun): 0.0 expected (likely range 0.0 to 0.0)" in built.text


@pytest.mark.parametrize("bounds,listed", [(True, 13), (False, 40)])
def test_compose_lists_long_results_within_the_claim_cap_and_says_so(bounds, listed):
    """One claim per figure and at most claims.MAX_CLAIMS (40) per answer, which is never raised:
    13 days with a range (3 figures each), 40 without; the rest are counted, not hidden."""
    cols = ["area", "date", "crime_type", "predicted", *(["low", "high"] if bounds else [])]
    start = dt.date(2026, 12, 20)
    rows = [{"area": "75th Precinct", "date": (start + dt.timedelta(days=i)).isoformat(),
             "crime_type": "Robbery", "predicted": 3.0,
             **({"low": 2.0, "high": 4.5} if bounds else {})} for i in range(70)]
    built = forecast_answer.compose(ev_for(rows, cols), [{"cutoff": "2026-09-30"}] * 70, [])
    assert check(built) == []
    assert len(bullet_rows(built.text)) == listed
    assert f"(The first {listed} of 70 forecast rows" in built.text
    assert len(built.claims) <= 40


def test_compose_labels_several_crime_types():
    cols = ["area", "date", "crime_type", "predicted", "low", "high"]
    rows = [{"area": "75th Precinct", "date": "2026-12-20", "crime_type": t, "predicted": p,
             "low": p - 1, "high": p + 1} for t, p in (("Robbery", 3.0), ("Burglary", 2.0))]
    built = forecast_answer.compose(ev_for(rows, cols), [{"cutoff": "2026-09-30"}] * 2, [])
    assert check(built) == []
    assert ", Robbery:" in built.text and ", Burglary:" in built.text and "—" not in built.text
    assert built.chart["color"] == "crime_type"


def test_written_path_still_rejects_an_unbound_percent():
    """The typed facts bind the code-built text only: the packet the answer model is checked
    against is unchanged, so "80%" without a source is still rejected there."""
    cols = ["area", "date", "crime_type", "predicted", "low", "high"]
    rows = [{"area": "75th Precinct", "date": "2026-12-20", "crime_type": "Robbery",
             "predicted": 3.0, "low": 2.0, "high": 4.5}]
    ev = ev_for(rows, cols)
    claims = [evidence.cell_claim(ev, 0, c) for c in ("predicted", "low", "high")]
    text = "Robbery, 2026-12-20: 3.0 expected (likely range 2.0 to 4.5), an 80% range."
    problems, _ = evidence.validate_answer(text, ev, claims)
    assert problems and "80%" in problems[0]


def test_data_only_answer_lists_every_forecast_day():
    cols = ["area", "date", "crime_type", "predicted", "low", "high"]
    rows = [{"area": "75th Precinct", "date": d.isoformat(), "crime_type": "Robbery",
             "predicted": 3.0, "low": 2.0, "high": 4.5} for d in DATES]
    ev = ev_for(rows, cols)
    text = evidence.data_only_answer(ev)
    assert sum(1 for ln in text.splitlines() if ln.startswith("- ")) == 7
    assert "see the table" not in text
    assert evidence.validate_answer(text, ev, evidence.data_only_claims(ev))[0] == []
    other = ev_for(rows, cols)
    other.dataset = None  # other results keep their five-row summary
    assert sum(1 for ln in evidence.data_only_answer(other).splitlines()
               if ln.startswith("- ")) == 5


# ── the API turn, end to end ──


async def api_turn(chat, monkeypatch, message, behaviour, thread="t-1"):
    """One question through api._run_turn (the real graph, the real model layer over fake
    provider calls); returns the events sent to the page."""
    real_models(monkeypatch, behaviour)
    sent: list[dict] = []

    class Channel:
        async def send(self, item):
            sent.append(item)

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

    class Client:
        @contextlib.contextmanager
        def start_as_current_observation(self, **_kw):
            yield Observation()

        def get_current_trace_id(self):
            return None

    async def no_cache(*_a, **_k):
        return False

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(api, "app_state", {"graph": chat.graph, "threads": Guard(),
                                           "capacity": Guard(), "cp_pool": None})
    monkeypatch.setattr(api, "settings", lambda: SimpleNamespace(slot_wait_s=1.0,
                                                                 groq_model=MAIN))
    monkeypatch.setattr(api, "get_client", lambda: Client())
    monkeypatch.setattr(api, "propagate_attributes", lambda **_k: contextlib.nullcontext())
    monkeypatch.setattr(api, "CallbackHandler", BaseCallbackHandler)
    monkeypatch.setattr(api, "_replay_cached", no_cache)
    monkeypatch.setattr(api, "_touch_thread", nothing)
    req = api.ChatRequest(message=message, thread_id=(thread * 12)[:12])
    # Chat's turns use thread ids like "t-1": run the API turn on the same conversation.
    req.thread_id = thread
    await api._run_turn(req, message, Channel())
    return sent
