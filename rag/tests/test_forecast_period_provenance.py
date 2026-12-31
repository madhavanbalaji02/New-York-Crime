"""Forecast periods come from the user's words or a fixed default, never from the planner.

Production (2026-12-18): "what about murder prediction using ml model" -> "violent" -> "Queens".
The user named no period, the planner wrote one (2026-12-17 to 2026-12-24) and it was shown as
"Period: ..." instead of as the disclosed 7-day default; on another run the same message got
the default. Here every planner response is a fake, and the outcome must not depend on it."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from test_forecast_conversation import MURDER_ML, NEXT_7, TODAY, Chat, asked_without_cost

from nyc_crime_rag import agent, forecast_slots
from nyc_crime_rag.evidence import Evidence, data_only_answer
from nyc_crime_rag.forecast_slots import (
    PERIOD_DEFAULT,
    PERIOD_PRESERVED,
    PERIOD_USER,
    explicit_window,
    names_past_period,
)

# Dates a planner might invent for a message that names none.
INVENTED = [
    {},
    {"time_start": "2026-12-17", "time_end": "2026-12-24"},  # what production saw
    {"time_start": "2026-12-01", "time_end": "2026-12-31"},
    {"time_start": "2027-03-01", "time_end": "2027-03-31"},
    {"time_start": "2026-12-18", "time_end": "2026-12-18"},
]


@pytest.fixture
def chat(monkeypatch):
    c = Chat(monkeypatch)
    # These tests pin what the answer model is given and the data-only text: the written-answer
    # path (a forecast answer is otherwise written by code; tests/test_explicit_forecast.py).
    monkeypatch.setattr(agent.forecast_answer, "compose", lambda *a, **k: None)

    async def write(_system, user):  # an empty reply, read by the real contract parser
        c.answer_calls += 1
        c.packets.append(user)
        return agent.parse_contract("")
    monkeypatch.setattr(agent, "_write", write)
    return c


def robbery(extra: dict | None = None) -> dict:
    return {"intent": "forecast", "crime_types": ["Robbery"]} | (extra or {})


def evidence_packet(chat: Chat) -> dict:
    return json.loads(chat.packets[-1].split("\n", 1)[-1]) if chat.packets else {}


def text_of(chat: Chat) -> str:
    """What the last turn said: a clarification's fixed text, or the streamed answer."""
    if chat.out.get("route") == "clarify":
        return chat.out["answer"]
    n = chat.turn_events
    return "".join(d for e, d in chat.events[n:] if e == "token")


@pytest.fixture(autouse=True)
def _mark_turns(monkeypatch):
    say = Chat.say

    async def marked(self, *a, **k):
        self.turn_events = len(self.events)
        return await say(self, *a, **k)
    monkeypatch.setattr(Chat, "say", marked)


def packet_has(chat: Chat, text: str) -> bool:
    return any(text in p for p in chat.packets)


# ── no period named: the default, whatever the planner wrote ──


@pytest.mark.parametrize("invented", INVENTED)
@pytest.mark.asyncio
async def test_forecast_robberies_ignores_a_planner_period(chat, invented):
    await chat.say("Forecast robberies", robbery(invented))
    asked_without_cost(chat)
    assert chat.window == NEXT_7
    assert chat.slots["period_source"] == PERIOD_DEFAULT
    assert chat.slots["period_defaulted"] is True
    assert chat.slots["defaulted"] == ["period"] and chat.slots["missing"] == ["area"]
    assert "If you don't name a period, I'll use the next 7 days (2026-12-18 to 2026-12-24)" \
        in text_of(chat)


@pytest.mark.parametrize("invented", INVENTED)
@pytest.mark.asyncio
async def test_identical_input_gives_identical_behaviour(monkeypatch, invented):
    """The same conversation with any planner dates: same questions, same query, same text."""
    chat = Chat(monkeypatch)
    chat.turn_events = 0
    await chat.say("Forecast robberies", robbery(invented))
    first = chat.out["answer"]
    await chat.say("Brooklyn")
    assert chat.planned == 0
    assert first.endswith("(2026-12-18 to 2026-12-24).")
    assert chat.queried == [("by_type", "Brooklyn", ("Robbery",), dt.date(2026, 12, 18),
                             dt.date(2026, 12, 24))]
    assert chat.out["description"]["period_source"] == PERIOD_DEFAULT


@pytest.mark.parametrize("invented", INVENTED)
@pytest.mark.asyncio
@pytest.mark.usefixtures("model_writes")
async def test_murder_violent_queens_uses_the_disclosed_default(chat, invented):
    await chat.say(MURDER_ML[0], MURDER_ML[1] | invented)
    asked_without_cost(chat)
    assert chat.window == NEXT_7 and chat.slots["period_source"] == PERIOD_DEFAULT
    assert "If you don't name a period, I'll use the next 7 days" in text_of(chat)
    await chat.say("violent")
    asked_without_cost(chat)
    assert chat.planned == 0 and chat.window == NEXT_7
    assert chat.slots["defaulted"] == ["period"] and chat.slots["missing"] == ["area"]
    await chat.say("Queens")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert len(chat.queried) == 1
    assert chat.queried[0][3:] == (dt.date(2026, 12, 18), dt.date(2026, 12, 24))
    # disclosed in the evidence packet, the data-only answer and the caveats
    assert packet_has(chat, '"period_source": "deterministic_default"')
    assert "Period: 2026-12-18 to 2026-12-24 (default: the next 7 days; no period was named)" \
        in text_of(chat)
    assert any("No period was named" in c for c in chat.out["caveats"])


# ── a period the user named ──


@pytest.mark.parametrize("message,window", [
    ("Forecast robberies in Brooklyn tomorrow", ("2026-12-18", "2026-12-18")),
    ("Forecast robberies in Brooklyn next week", ("2026-12-18", "2026-12-24")),
    ("Forecast robberies in Brooklyn for the next 3 days", ("2026-12-18", "2026-12-20")),
    ("Forecast robberies in Brooklyn on December 22", ("2026-12-22", "2026-12-22")),
    ("Forecast robberies in Brooklyn from Dec 20 to Dec 22", ("2026-12-20", "2026-12-22")),
    ("Forecast robberies in Brooklyn 2026-12-19 to 2026-12-21", ("2026-12-19", "2026-12-21")),
    ("Pronóstico de robos en Brooklyn la próxima semana", ("2026-12-18", "2026-12-24")),
    ("Pronóstico de robos en Brooklyn mañana", ("2026-12-18", "2026-12-18")),
    ("Pronóstico de robos en Brooklyn del 20 al 22 de diciembre", ("2026-12-20", "2026-12-22")),
    ("Pronóstico de robos en Brooklyn los próximos 3 días", ("2026-12-18", "2026-12-20")),
])
@pytest.mark.parametrize("invented", INVENTED[1:3])
@pytest.mark.asyncio
async def test_a_named_period_is_used_and_marked_explicit(chat, message, window, invented):
    await chat.say(message, robbery({"places": ["Brooklyn"]} | invented))
    assert chat.out["outcome"] == "answered"
    assert chat.window == window
    assert chat.slots["period_source"] == PERIOD_USER and chat.slots["period_defaulted"] is False
    assert chat.slots["defaulted"] == []
    assert chat.queried[0][3:] == (dt.date.fromisoformat(window[0]),
                                   dt.date.fromisoformat(window[1]))
    assert "Period: " in text_of(chat) and "default" not in text_of(chat)
    assert not any("No period was named" in c for c in chat.out["caveats"])


@pytest.mark.asyncio
async def test_a_period_reply_with_a_year_is_still_a_slot_reply(chat):
    await chat.say("Forecast robberies", robbery())
    await chat.say("between Dec 20 and Dec 22, 2026")
    asked_without_cost(chat)
    assert chat.planned == 0  # read without the planner
    assert chat.window == ("2026-12-20", "2026-12-22")
    assert chat.slots["period_source"] == PERIOD_USER and chat.slots["defaulted"] == []


# ── follow-ups keep the resolved period and its provenance ──


@pytest.mark.asyncio
async def test_area_only_follow_up_keeps_a_named_period(chat):
    await chat.say("Forecast robberies in Brooklyn tomorrow",
                   robbery({"places": ["Brooklyn"]}))
    await chat.say("Queens")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert chat.window == ("2026-12-18", "2026-12-18")
    assert chat.slots["period_source"] == PERIOD_PRESERVED
    assert chat.slots["period_defaulted"] is False


@pytest.mark.asyncio
async def test_crime_type_only_follow_up_keeps_a_named_period(chat):
    await chat.say("Forecast robberies in Brooklyn next week", robbery({"places": ["Brooklyn"]}))
    await chat.say("burglary")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert chat.window == ("2026-12-18", "2026-12-24")
    assert chat.plan["crime_types"] == ["Burglary"] and chat.area_names() == ["Brooklyn"]
    assert chat.slots["period_source"] == PERIOD_PRESERVED


@pytest.mark.asyncio
async def test_follow_ups_keep_a_default_period_a_default(chat):
    await chat.say("Forecast robberies in Brooklyn", robbery({"places": ["Brooklyn"]}))
    assert chat.slots["period_source"] == PERIOD_DEFAULT
    await chat.say("Queens")
    assert chat.window == NEXT_7 and chat.slots["period_source"] == PERIOD_DEFAULT
    await chat.say("burglary")
    assert chat.window == NEXT_7 and chat.slots["period_source"] == PERIOD_DEFAULT
    assert "(default: the next 7 days" in text_of(chat)


@pytest.mark.asyncio
async def test_a_planner_follow_up_keeps_the_period_not_the_planners(chat):
    """A follow-up long enough for the planner, which writes its own dates."""
    await chat.say("Forecast robberies in Brooklyn tomorrow", robbery({"places": ["Brooklyn"]}))
    await chat.say("and what would that forecast look like for Queens instead, please?",
                   robbery({"places": ["Queens"], "time_start": "2027-01-01",
                            "time_end": "2027-01-31"}))
    assert chat.planned == 1
    assert chat.window == ("2026-12-18", "2026-12-18")
    assert chat.slots["period_source"] == PERIOD_PRESERVED


@pytest.mark.asyncio
async def test_a_new_forecast_question_does_not_inherit_a_named_period(chat):
    await chat.say("Forecast robberies in Brooklyn tomorrow", robbery({"places": ["Brooklyn"]}))
    await chat.say("Forecast burglaries in Queens", {"intent": "forecast",
                                                     "crime_types": ["Burglary"],
                                                     "places": ["Queens"],
                                                     "time_start": "2026-12-18",
                                                     "time_end": "2026-12-18"}, thread="t-new")
    assert chat.window == NEXT_7 and chat.slots["period_source"] == PERIOD_DEFAULT


# ── the data/forecast switch reads the words, not the planner's dates ──


@pytest.mark.parametrize("invented", [{}, {"time_start": "2023-01-01", "time_end": "2023-12-31"},
                                      {"time_start": "2026-12-01", "time_end": "2026-12-16"}])
@pytest.mark.asyncio
async def test_forecast_words_with_no_past_period_are_a_forecast_whatever_the_dates(
        chat, invented):
    await chat.say("Forecast robberies", {"intent": "data", "crime_types": ["Robbery"]}
                   | invented)
    assert chat.plan["intent"] == "forecast" and chat.window == NEXT_7


@pytest.mark.parametrize("message", ["murder prediction for 2023", "predicted robberies last year",
                                     "robbery predictions from Dec 1 to Dec 5"])
def test_a_named_past_period_is_historical(message):
    assert names_past_period(message, TODAY)


@pytest.mark.parametrize("message", ["forecast robberies", "forecast robberies next week",
                                     "forecast robberies for December 22", "predict 2027",
                                     "forecast robberies today"])
def test_a_future_or_missing_period_is_not_historical(message):
    assert not names_past_period(message, TODAY)


# ── stored provenance ──


def test_a_replayed_answer_without_provenance_is_a_default():
    last = {"semantic": {"intent": "forecast", "crime_types": ["Robbery"],
                         "time_start": "2026-12-01", "time_end": "2026-12-31"}, "places": []}
    slots = forecast_slots.from_last(last)
    assert slots["period_source"] == PERIOD_DEFAULT and slots["period_defaulted"] is True
    assert forecast_slots.from_last({**last, "period_source": PERIOD_USER})[
        "period_source"] == PERIOD_USER


@pytest.mark.asyncio
async def test_the_answered_turn_records_the_provenance(chat):
    await chat.say("Forecast robberies in Brooklyn tomorrow", robbery({"places": ["Brooklyn"]}))
    assert chat.out["last"]["period_source"] == PERIOD_USER


def test_data_only_answer_labels_a_default_period():
    ev = Evidence(question="q", intent="forecast", period="2026-12-18 to 2026-12-24",
                  period_source=PERIOD_DEFAULT, columns=["area", "predicted"],
                  rows=[{"area": "Queens", "predicted": 4.0}], row_count=1)
    assert "Period: 2026-12-18 to 2026-12-24 (default: the next 7 days; no period was named)" \
        in data_only_answer(ev)
    assert '"period_source": "deterministic_default"' in ev.for_prompt(30)
    ev.period_source = PERIOD_USER
    assert "default" not in data_only_answer(ev)


# ── the explicit-window reader ──


@pytest.mark.parametrize("message,expected", [
    ("tomorrow", ("2026-12-18", "2026-12-18")),
    ("next week", ("2026-12-18", "2026-12-24")),
    ("the next 10 days", ("2026-12-18", "2026-12-27")),
    ("December 20", ("2026-12-20", "2026-12-20")),
    ("Dec 20th, 2026", ("2026-12-20", "2026-12-20")),
    ("20 December", ("2026-12-20", "2026-12-20")),
    ("2026-12-20", ("2026-12-20", "2026-12-20")),
    ("December 20-24", ("2026-12-20", "2026-12-24")),
    ("December 20 to 24, 2026", ("2026-12-20", "2026-12-24")),
    ("between Dec 20 and Dec 24", ("2026-12-20", "2026-12-24")),
    ("from 2026-12-20 to 2026-12-24", ("2026-12-20", "2026-12-24")),
    ("Dec 30 to Jan 2", ("2026-12-30", "2027-01-02")),
    ("January 3", ("2027-01-03", "2027-01-03")),
    ("this weekend", ("2026-12-19", "2026-12-20")),
    ("in March", ("2027-03-01", "2027-03-31")),
    ("March 2027", ("2027-03-01", "2027-03-31")),
    ("mañana", ("2026-12-18", "2026-12-18")),
    ("la próxima semana", ("2026-12-18", "2026-12-24")),
    ("los próximos 10 días", ("2026-12-18", "2026-12-27")),
    ("20 de diciembre", ("2026-12-20", "2026-12-20")),
    ("del 20 al 24 de diciembre", ("2026-12-20", "2026-12-24")),
    ("este fin de semana", ("2026-12-19", "2026-12-20")),
    ("en marzo", ("2027-03-01", "2027-03-31")),
])
def test_explicit_windows(message, expected):
    w = explicit_window(message, TODAY)
    assert w is not None and (w.start.isoformat(), w.end.isoformat()) == expected


@pytest.mark.parametrize("message", [
    "forecast robberies", "may I see the robbery forecast", "forecast for 3 precincts",
    "por la mañana", "Feb 30", "precinct 75", "forecasts for may be wrong", "Robbery in Queens",
])
def test_no_explicit_window(message):
    assert explicit_window(message, TODAY) is None


def test_no_planner_dates_reach_the_forecast_slots():
    """Unit level: whatever the planner wrote, with no words naming a period."""
    for invented in INVENTED:
        plan, slots, _, note = agent._forecast_request(
            robbery(invented), "Forecast robberies", TODAY, {}, None)
        assert (plan["time_start"], plan["time_end"]) == NEXT_7
        assert slots["period_source"] == PERIOD_DEFAULT and note is None
