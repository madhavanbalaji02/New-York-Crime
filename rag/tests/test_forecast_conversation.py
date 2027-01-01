"""Forecast conversations through the whole graph: slots filled deterministically across turns,
availability classified, no model call or forecast query while a slot is missing (the
planner, place lookup, forecast tables and answer model are fakes; synthetic data only).

Reproduces the production conversation "what about murder prediction using ml model" ->
"forecast" -> "murder", which queried a citywide Murder forecast that doesn't exist, answered
"No records matched this question" and lost the crime type on the second turn."""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver
from plans import BROOKLYN, CTX, P75, QUEENS, area

from nyc_crime_rag import agent, forecast_slots, llm, resolve, semantic
from nyc_crime_rag.forecast_slots import Coverage

pytestmark = pytest.mark.asyncio

TODAY = dt.date(2026, 12, 17)
FIRST, LAST = dt.date(2026, 10, 1), dt.date(2026, 12, 24)
TARGETS = frozenset({*forecast_slots.FORECAST_CRIME_TYPES, *forecast_slots.FORECAST_CATEGORIES,
                     "total"})
JAMAICA = area("neighborhood", "QN1201", "Jamaica")
NO_ROWS = area("precinct", 999, "999th Precinct")


class Chat:
    """The graph with fakes; `say` runs one turn and records what it cost."""

    def __init__(self, monkeypatch):
        self.plans: list[dict] = []
        self.planner_calls = self.answer_calls = 0
        self.queries: list[tuple] = []
        self.events: list[tuple[str, object]] = []
        self.packets: list[str] = []  # what the answer model was given
        self.last_day = LAST
        self.places = {"brooklyn": BROOKLYN, "queens": QUEENS, "75th precinct": P75,
                       "jamaica": JAMAICA, "999th precinct": NO_ROWS}
        self.graph = agent.build_graph(MemorySaver())
        self.out: dict = {}
        self._patch(monkeypatch)

    def _patch(self, mp):
        async def invoke(_model, _messages):
            self.planner_calls += 1
            if not self.plans:
                raise AssertionError("the planner was called for a slot reply")
            raw = self.plans.pop(0)
            if isinstance(raw, Exception):
                raise raw
            return agent.Plan(**({"places": [], "crime_types": []} | raw))

        async def ctx():
            return {**CTX, "today": TODAY.isoformat()}

        async def lookup(_read, name):
            if name.lower() == "springfield":
                return {"primary": None, "candidates": [],
                        "ambiguous": ["Springfield Gardens (North)", "Springfield Gardens (South)"]}
            hit = self.places.get(name.lower())
            return {"primary": hit["primary"], "candidates": []} if hit else {"primary": None}

        async def no_building(_name):
            return None

        async def coverage():
            c = Coverage(FIRST, self.last_day, dt.date(2026, 9, 30), TARGETS)
            return {"neighborhood": c, "precinct": c, "council_district": c}

        async def by_type(area_, types, start, end):
            self.queries.append(("by_type", area_ and area_["name"], tuple(types), start, end))
            if area_ and area_["id"] == "999":
                return ["date", "crime_type", "predicted", "low", "high"], [], False
            rows = [{"date": start.isoformat(), "crime_type": t,
                     "predicted": 0.0 if t == "Burglary" else 4.0,
                     "low": 0.0 if t == "Burglary" else 2.0,
                     "high": 0.0 if t == "Burglary" else 6.0} for t in types]
            return ["date", "crime_type", "predicted", "low", "high"], rows, False

        async def totals(area_, start, end):
            self.queries.append(("total", area_ and area_["name"], (), start, end))
            return ["date", "predicted_crimes"], [{"date": start.isoformat(),
                                                   "predicted_crimes": 40.0}], False

        async def write(_system, user):
            self.answer_calls += 1
            self.packets.append(user)
            return agent.parse_contract("")  # rejected (no claims block): data-only answer

        async def no_retrieval(*a, **k):
            return {"examples": [], "glossary": [], "profiles": []}

        mp.setattr(agent.llm, "invoke", invoke)
        mp.setattr(agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
            with_structured_output=lambda *a, **k: None))
        mp.setattr(agent, "data_context", ctx)
        mp.setattr(agent, "aresolve_place", lookup)
        mp.setattr(agent, "_locate_building", no_building)
        mp.setattr(agent, "emit", lambda e, d: self.events.append((e, d)))
        mp.setattr(agent, "_write", write)
        mp.setattr(agent, "_retrieve", no_retrieval)
        mp.setattr(agent, "settings", lambda: SimpleNamespace(
            history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics",
            max_query_attempts=3))
        mp.setattr(agent, "today_ny", lambda: TODAY)
        mp.setattr(resolve, "today_nyc", lambda: TODAY)
        mp.setattr(agent.forecast, "type_coverage", coverage)
        mp.setattr(agent.forecast, "total_coverage", coverage)
        mp.setattr(agent.forecast, "crime_type_forecast", by_type)
        mp.setattr(agent.forecast, "total_forecast", totals)

    async def say(self, message: str, planner: dict | None = None,
                  thread: str = "t-1") -> dict:
        if planner is not None:
            self.plans.append({"standalone_question": message} | planner)
        self.before = (self.planner_calls, self.answer_calls, len(self.queries))
        self.out = await self.graph.ainvoke(
            {"message": message}, {"configurable": {"thread_id": thread}})
        if planner is not None and self.planned == 0 and self.plans:
            # An explicit forecast request is planned by code: the planner output queued for
            # this turn was not used and must not answer the next one.
            self.plans.pop()
        return self.out

    # what the last turn cost
    @property
    def planned(self) -> int:
        return self.planner_calls - self.before[0]

    @property
    def answered(self) -> int:
        return self.answer_calls - self.before[1]

    @property
    def queried(self) -> list[tuple]:
        return self.queries[self.before[2]:]

    @property
    def slots(self) -> dict:
        return self.out.get("forecast_slots") or {}

    @property
    def plan(self) -> dict:
        return self.out["plan"]

    @property
    def window(self) -> tuple[str, str]:
        return self.plan["time_start"], self.plan["time_end"]

    def area_names(self) -> list[str]:
        return [p["primary"]["name"] for p in self.out.get("places") or []]


@pytest.fixture
def chat(monkeypatch):
    return Chat(monkeypatch)


MURDER_ML = ("what about murder prediction using ml model",
             {"intent": "forecast", "crime_types": ["Murder"]})
ROBBERY = ("Forecast robberies", {"intent": "forecast", "crime_types": ["Robbery"]})
NEXT_7 = ("2026-12-18", "2026-12-24")


def asked_without_cost(chat: Chat) -> None:
    """A slot question: fixed text, no answer model, no forecast query."""
    assert chat.out["route"] == "clarify" and chat.out["outcome"] == "clarify"
    assert chat.answered == 0 and chat.queried == []


# ── Phase 1: the production conversation ──


async def test_production_conversation_before_the_fix_is_now_three_questions(chat):
    """Turn 1 used to query a citywide Murder forecast (0 rows, "No records matched"),
    turn 2's planner question dropped Murder, turn 3 queried citywide Murder again."""
    await chat.say(*MURDER_ML)
    asked_without_cost(chat)
    assert chat.planned == 1
    assert chat.slots["status"] == "pending"
    assert chat.slots["reason"] == "unsupported_crime_type"
    assert chat.slots["rejected_types"] == ["Murder"]
    assert chat.slots["missing"] == ["crime_type", "area"]
    assert "Violent" in chat.out["answer"] and "No records" not in chat.out["answer"]
    assert chat.window == NEXT_7 and chat.slots["period_defaulted"] is True

    await chat.say("forecast", {"intent": "forecast", "clarification": "Which crime type?"})
    asked_without_cost(chat)
    assert chat.planned == 0  # a slot reply: the stored request, not a new plan
    assert chat.slots["rejected_types"] == ["Murder"]  # not erased by "forecast"

    await chat.say("murder", {"intent": "forecast", "crime_types": ["Murder"]})
    asked_without_cost(chat)
    assert chat.planned == 0 and chat.slots["reason"] == "unsupported_crime_type"
    assert chat.slots["missing"] == ["crime_type", "area"]


async def test_the_first_question_alone_never_runs_an_empty_query(chat):
    await chat.say(*MURDER_ML)
    asked_without_cost(chat)
    assert chat.out.get("rows") == []


# ── Phase 6: multi-turn behaviour (1-25) ──


async def test_01_initial_question_asks_for_the_area(chat):
    await chat.say(*ROBBERY)
    asked_without_cost(chat)
    # the default window is resolved and disclosed, not missing
    assert chat.slots["missing"] == ["area"] and chat.slots["defaulted"] == ["period"]
    assert chat.slots["period_defaulted"] is True
    text = chat.out["answer"]
    assert text.startswith("I can forecast reported complaints for Robbery.")
    assert "Which area should I use" in text
    assert "next 7 days (2026-12-18 to 2026-12-24)" in text


async def test_02_the_crime_type_stays_in_the_stored_plan(chat):
    await chat.say(*ROBBERY)
    assert chat.slots["plan"]["crime_types"] == ["Robbery"]
    await chat.say(*MURDER_ML, thread="t-2")
    assert chat.slots["rejected_types"] == ["Murder"]  # remembered as refused, not dropped


async def test_03_forecast_alone_does_not_erase_the_slots(chat):
    await chat.say(*ROBBERY)
    await chat.say("forecast")
    asked_without_cost(chat)
    assert chat.planned == 0 and chat.plan["crime_types"] == ["Robbery"]
    # the default window is resolved and disclosed, not missing
    assert chat.slots["missing"] == ["area"] and chat.slots["defaulted"] == ["period"]
    assert chat.slots["period_defaulted"] is True


async def test_04_murder_alone_does_not_execute(chat):
    await chat.say(*ROBBERY)
    await chat.say("murder")
    asked_without_cost(chat)
    assert chat.slots["reason"] == "unsupported_crime_type"


async def test_05_an_area_reply_fills_only_the_area(chat):
    await chat.say(*ROBBERY)
    await chat.say("Brooklyn")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert chat.area_names() == ["Brooklyn"]
    assert chat.plan["crime_types"] == ["Robbery"] and chat.window == NEXT_7
    assert chat.queried == [("by_type", "Brooklyn", ("Robbery",), dt.date(2026, 12, 18),
                             dt.date(2026, 12, 24))]


async def test_06_a_period_reply_fills_only_the_period(chat):
    await chat.say(*ROBBERY)
    await chat.say("tomorrow")
    asked_without_cost(chat)
    assert chat.window == ("2026-12-18", "2026-12-18")
    assert chat.slots["period_defaulted"] is False and chat.slots["missing"] == ["area"]
    assert chat.plan["crime_types"] == ["Robbery"]
    assert "Period: 2026-12-18 to 2026-12-18" in chat.out["answer"]


async def test_07_area_and_period_in_one_reply(chat):
    await chat.say(*ROBBERY)
    await chat.say("Brooklyn next week")
    assert chat.out["outcome"] == "answered" and chat.planned == 0
    assert chat.area_names() == ["Brooklyn"] and chat.window == NEXT_7


async def test_08_changing_the_crime_type_keeps_area_and_period(chat):
    await chat.say(*MURDER_ML)
    await chat.say("Brooklyn")
    asked_without_cost(chat)  # still no supported target
    assert chat.slots["missing"] == ["crime_type"]
    await chat.say("tomorrow")
    asked_without_cost(chat)
    await chat.say("robbery")
    assert chat.out["outcome"] == "answered" and chat.planned == 0
    assert chat.plan["crime_types"] == ["Robbery"] and chat.area_names() == ["Brooklyn"]
    assert chat.window == ("2026-12-18", "2026-12-18")


async def test_09_changing_the_period_keeps_type_and_area(chat):
    await chat.say("Forecast robberies in Brooklyn next week",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert chat.out["outcome"] == "answered"
    await chat.say("the next 3 days")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert chat.window == ("2026-12-18", "2026-12-20")
    assert chat.plan["crime_types"] == ["Robbery"] and chat.area_names() == ["Brooklyn"]


async def test_10_what_about_queens_keeps_type_and_period(chat):
    await chat.say("Forecast burglaries in Brooklyn tomorrow",
                   {"intent": "forecast", "crime_types": ["Burglary"], "places": ["Brooklyn"]})
    await chat.say("What about Queens?")
    assert chat.planned == 0 and chat.out["follow_up"] == ["places"]
    assert chat.area_names() == ["Queens"] and chat.plan["crime_types"] == ["Burglary"]
    assert chat.window == ("2026-12-18", "2026-12-18")


async def test_11_a_new_chat_does_not_inherit_slots(chat):
    await chat.say(*ROBBERY, thread="old")
    await chat.say("Brooklyn", {"intent": "data", "places": ["Brooklyn"],
                                "clarification": "What would you like to know about Brooklyn?"},
                   thread="new")
    assert chat.planned == 1  # a fresh thread has nothing to fill: the planner reads it
    assert chat.slots == {} and chat.out["route"] == "clarify"


async def test_12_conversations_are_isolated(chat):
    await chat.say(*ROBBERY, thread="a")
    await chat.say("Forecast burglaries", {"intent": "forecast", "crime_types": ["Burglary"]},
                   thread="b")
    await chat.say("Queens", thread="a")
    assert chat.plan["crime_types"] == ["Robbery"] and chat.area_names() == ["Queens"]
    await chat.say("Brooklyn", thread="b")
    assert chat.plan["crime_types"] == ["Burglary"] and chat.area_names() == ["Brooklyn"]


async def test_13_an_ambiguous_area_is_asked_about(chat):
    await chat.say(*ROBBERY)
    await chat.say("Springfield")
    asked_without_cost(chat)
    assert "Springfield Gardens (North)" in chat.out["answer"]
    assert chat.plan["crime_types"] == ["Robbery"]


async def test_14_an_unsupported_geography_is_named(chat):
    await chat.say("Forecast robberies in Hoboken",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Hoboken"]})
    asked_without_cost(chat)
    assert chat.slots["reason"] == "unsupported_geography"
    assert "for that place" in chat.out["answer"] and "precincts" in chat.out["answer"]
    assert "Hoboken" not in chat.out["answer"]  # a name nothing recognized is not repeated
    await chat.say("Queens")  # the stored request continues
    assert chat.out["outcome"] == "answered" and chat.plan["crime_types"] == ["Robbery"]


async def test_15_an_unsupported_target_lists_the_supported_ones(chat):
    await chat.say("Predict rapes in Queens",
                   {"intent": "forecast", "crime_types": ["Rape"], "places": ["Queens"]})
    asked_without_cost(chat)
    text = chat.out["answer"]
    for name in (*forecast_slots.FORECAST_CRIME_TYPES, "Violent", "Property",
                 "all reported complaints"):
        assert name in text
    assert chat.slots["missing"] == ["crime_type"]  # Queens is kept
    await chat.say("violent")
    assert chat.out["outcome"] == "answered" and chat.area_names() == ["Queens"]
    assert chat.queried[0][2] == ("Violent",)


@pytest.mark.usefixtures("model_writes")
async def test_16_a_zero_forecast_row_is_shown_as_zero(chat, monkeypatch):
    # The answer model's packet: the written-answer path (the code-built forecast answer shows
    # a zero row too: tests/test_explicit_forecast.py).
    monkeypatch.setattr(agent.forecast_answer, "compose", lambda *a, **k: None)
    await chat.say("Forecast burglaries in Queens tomorrow",
                   {"intent": "forecast", "crime_types": ["Burglary"], "places": ["Queens"]})
    assert chat.out["outcome"] == "answered"
    assert chat.out["rows"][0]["predicted"] == 0.0
    # The model gets the zero as a forecast value, and the code-written fallback shows it.
    assert '"predicted": 0.0' in chat.packets[-1]
    fallback = agent.data_only_answer(agent.build_evidence(chat.out))
    assert "No records" not in fallback and re.search(r"\b0(\.0)?\b", fallback)


async def test_17_an_empty_result_is_never_called_zero(chat):
    await chat.say("Forecast robberies in the 999th Precinct",
                   {"intent": "forecast", "crime_types": ["Robbery"],
                    "places": ["999th Precinct"]})
    assert chat.out["outcome"] == "unavailable" and chat.answered == 0
    text = chat.out["answer"]
    assert "not a forecast of zero" in text and "No records matched" not in text
    assert chat.out["description"]["reason"] == "no_matching_forecast"


async def test_18_a_period_beyond_coverage_reports_the_dates(chat):
    await chat.say("Forecast robberies in Brooklyn in March 2027",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"],
                    "time_start": "2027-03-01", "time_end": "2027-03-31"})
    assert chat.out["outcome"] == "unavailable" and chat.queried == []
    assert chat.out["description"]["reason"] == "outside_forecast_horizon"
    assert "2026-10-01 to 2026-12-24" in chat.out["answer"]


async def test_19_partial_coverage_is_labelled(chat):
    await chat.say("Forecast robberies in Brooklyn for the next 14 days",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert chat.out["outcome"] == "answered"
    assert chat.queried[0][3:] == (dt.date(2026, 12, 18), dt.date(2026, 12, 24))
    assert any("limited to 2026-12-18 to 2026-12-24" in c for c in chat.out["caveats"])
    assert chat.out["description"]["requested_period"] == "2026-12-18 to 2026-12-31"
    notes = [d for e, d in chat.events if e == "resolved" and "limited" in (d.get("note") or "")]
    assert notes  # shown to the user before the answer, not only to the model


async def test_20_a_stale_pipeline_gets_a_controlled_reply(chat):
    chat.last_day = dt.date(2026, 12, 10)
    await chat.say("Forecast robberies in Brooklyn",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert chat.out["outcome"] == "unavailable" and chat.queried == []
    assert chat.out["description"]["reason"] == "forecast_pipeline_stale"
    assert "2026-12-10" in chat.out["answer"]


async def test_21_rate_limiting_is_unchanged(chat):
    await chat.say(*ROBBERY)
    chat.plans.append(llm.RateLimited(30))
    with pytest.raises(llm.RateLimited):
        await chat.say("How many robberies in Brooklyn in 2024?")
    # The stored request is intact for the next reply.
    await chat.say("Brooklyn")
    assert chat.out["outcome"] == "answered" and chat.plan["crime_types"] == ["Robbery"]


async def test_22_spanish_works_the_same(chat):
    await chat.say("pronóstico de asesinatos usando un modelo",
                   {"intent": "forecast", "crime_types": ["Murder"]})
    asked_without_cost(chat)
    assert "No hay un pronóstico propio para Murder" in chat.out["answer"]
    assert "categoría Violent" in chat.out["answer"]
    await chat.say("robos")
    asked_without_cost(chat)
    assert "¿Para qué zona" in chat.out["answer"]
    await chat.say("en Brooklyn la próxima semana")
    assert chat.out["outcome"] == "answered" and chat.planned == 0
    assert chat.plan["crime_types"] == ["Robbery"] and chat.window == NEXT_7


async def test_23_logs_carry_categories_not_the_conversation(chat, caplog):
    caplog.set_level(logging.DEBUG)
    await chat.say(*MURDER_ML)
    await chat.say("Brooklyn")
    await chat.say("robbery")
    text = "\n".join(r.getMessage() for r in caplog.records).lower()
    for private in ("murder", "brooklyn", "robbery", "ml model"):
        assert private not in text, private
    assert "unsupported_crime_type" in text


async def test_24_no_model_call_or_query_while_a_slot_is_missing(chat):
    await chat.say(*MURDER_ML)
    for reply in ("forecast", "murder", "next week", "forecast please"):
        await chat.say(reply)
        asked_without_cost(chat)
        assert chat.planned == 0
    assert chat.planner_calls == 1 and chat.answer_calls == 0 and chat.queries == []


async def test_25_follow_ups_use_the_stored_plan_not_prose(chat, monkeypatch):
    await chat.say(*ROBBERY)

    def no_prose(*a, **k):
        raise AssertionError("a slot reply read the conversation history")

    monkeypatch.setattr(agent, "_history", no_prose)
    config = {"configurable": {"thread_id": "t-1"}}
    state = (await chat.graph.aget_state(config)).values
    # Corrupt the stored prose: the slots, not the text, carry the request.
    turns = [{**t, "answer": "Forecast of burglaries in Queens.",
              "standalone_question": "burglaries in Queens"} for t in state["turns"]]
    await chat.graph.aupdate_state(config, {"turns": turns}, as_node="answer")
    await chat.say("Brooklyn")
    assert chat.plan["crime_types"] == ["Robbery"] and chat.area_names() == ["Brooklyn"]


# ── plan_node, route and the follow-up rule ──


async def test_a_forecast_after_a_count_is_a_new_request_not_a_merge(chat):
    """"what about ..." after a data answer used to merge into the data plan, keeping its
    intent: a forecast question became a historical count."""
    previous = semantic.normalize(semantic.SemanticFields().model_dump() | {
        "intent": "data", "standalone_question": "Murders in Brooklyn in 2024",
        "places": ["Brooklyn"], "crime_types": ["Murder"], "time_start": "2024-01-01",
        "time_end": "2024-12-31"}, "x")
    planned = {**previous, "intent": "forecast"}
    assert not semantic.is_follow_up("what about murder prediction", planned, previous)
    assert semantic.is_follow_up("what about 2023", previous, previous)


async def test_forecast_words_make_a_planned_data_question_a_forecast(chat):
    await chat.say("robbery prediction for Brooklyn",
                   {"intent": "data", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert chat.out["route"] == "forecast" and chat.plan["dataset"] == "forecast"


async def test_a_new_question_clears_the_pending_forecast(chat):
    await chat.say(*ROBBERY)
    chat.plans.append({"standalone_question": "q", "intent": "data", "crime_types": ["Robbery"],
                       "places": ["Brooklyn"], "time_start": "2024-01-01",
                       "time_end": "2024-12-31"})
    planned = await agent.plan_node({"message": "How many robberies in Brooklyn in 2024?",
                                     "forecast_slots": chat.slots, "turns": [{}]})
    # plan_node proposes the turn's slots (turn_slots); only the answer node commits them
    assert planned["turn_slots"] == {} and planned["plan"]["intent"] == "data"
    assert planned["plan"]["time_start"] == "2024-01-01"


async def test_explicit_citywide_is_an_area(chat):
    await chat.say(*ROBBERY)
    await chat.say("citywide")
    assert chat.out["outcome"] == "answered" and chat.queried[0][1] is None
    assert any("no likely range" in c for c in chat.out["caveats"])


async def test_all_complaints_uses_the_daily_totals(chat):
    await chat.say(*MURDER_ML)
    await chat.say("all crimes in Brooklyn")
    assert chat.out["outcome"] == "answered" and chat.queried[0][0] == "total"
    assert chat.out["description"]["bounds"] == "none for daily totals"


async def test_ml_wording_adds_the_method_note_without_figures(chat):
    await chat.say(*MURDER_ML)
    await chat.say("violent in Brooklyn")
    note = next(c for c in chat.out["caveats"] if c.startswith("How these forecasts"))
    assert "LightGBM" in note and "10th to 90th percentile" in note
    assert "2026-09-30" in note  # the trained-through date from the forecast table
    assert not re.search(r"\b(accura|MAE|RMSE|percent accurate)", note, re.IGNORECASE)


async def test_answered_forecast_shows_its_parameters(chat):
    await chat.say("Forecast robberies in the 75th Precinct next week",
                   {"intent": "forecast", "crime_types": ["Robbery"],
                    "places": ["75th Precinct"]})
    d = chat.out["description"]
    assert d["grain"] == "daily" and d["period"] == "2026-12-18 to 2026-12-24"
    assert d["model_data_through"] == "2026-09-30" and "percentile" in d["bounds"]
    assert "areas=['75th Precinct']" in chat.out["query"]
    assert any("not a measure of anyone's personal risk" in c for c in chat.out["caveats"])


async def test_default_period_is_said(chat):
    await chat.say("Forecast robberies in Brooklyn",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert any(c.startswith("No period was named, so this uses the next 7 days") for c in
               chat.out["caveats"])


async def test_six_area_limit_still_applies(chat):
    names = [f"{n}th precinct" for n in range(70, 77)]
    for i, n in enumerate(names):
        chat.places[n] = area("precinct", 70 + i, n)
    await chat.say("Forecast robberies", {"intent": "forecast", "crime_types": ["Robbery"],
                                          "places": names[:6]})
    assert chat.out["outcome"] == "answered" and len(chat.queried) == 6


# ── pure pieces ──


def test_forward_windows():
    w = forecast_slots.forward_window
    assert (w("next week", TODAY).start, w("next week", TODAY).end) == (
        dt.date(2026, 12, 18), dt.date(2026, 12, 24))
    assert w("tomorrow", TODAY).end == dt.date(2026, 12, 18)
    assert w("the next 10 days", TODAY).end == dt.date(2026, 12, 27)
    assert w("next two weeks", TODAY).end == dt.date(2026, 12, 31)
    assert w("la próxima semana", TODAY).end == dt.date(2026, 12, 24)
    assert w("robos por la mañana", TODAY) is None
    assert w("robberies in 2024", TODAY) is None


async def test_reply_reader_leaves_new_questions_to_the_planner():
    async def lookup(name):
        return {"primary": BROOKLYN["primary"]} if name == "Brooklyn" else {"primary": None}

    read = forecast_slots.read_reply
    for question in ("How many robberies in Brooklyn in 2024?", "what is the safest area",
                     "robberies last year", "who lives at 10 Main St", "tell me a joke"):
        assert await read(question, TODAY, lookup) is None, question
    r = await read("Brooklyn", TODAY, lookup)
    assert r.fields == ["places"] and r.crime_types is None and r.window is None
    r = await read("forecast", TODAY, lookup)
    assert r.fields == [] and r.forecast_word


def test_classify_reasons():
    c = Coverage(dt.date(2026, 12, 1), dt.date(2026, 12, 24), None, frozenset({"Robbery"}))
    d = dt.date
    assert forecast_slots.classify(d(2026, 12, 18), d(2026, 12, 20), TODAY, None,
                                   []).reason == "forecast_not_generated"
    assert forecast_slots.classify(d(2026, 12, 18), d(2026, 12, 20), TODAY, c,
                                   ["Burglary"]).reason == "forecast_not_generated"
    assert forecast_slots.classify(d(2027, 1, 5), d(2027, 1, 9), TODAY, c,
                                   ["Robbery"]).reason == "outside_forecast_horizon"
    stale = Coverage(d(2026, 12, 1), d(2026, 12, 15))
    assert forecast_slots.classify(d(2026, 12, 18), d(2026, 12, 24), TODAY, stale,
                                   []).reason == "forecast_pipeline_stale"
    av = forecast_slots.classify(d(2026, 12, 20), d(2026, 12, 30), TODAY, c, ["Robbery"])
    assert av.reason is None and av.partial and av.end == d(2026, 12, 24)


TAXONOMY = Path(__file__).resolve().parents[2] / "airflow/nyc_crime_scripts/taxonomy.py"


def _taxonomy() -> tuple[str, dict[str, set[str]], set[str]]:
    """(source, crime type -> its taxonomy categories, the categories a rollup sums)."""
    if not TAXONOMY.exists():
        pytest.skip("airflow code not checked out")
    src = TAXONOMY.read_text()
    names = re.search(r"PROPERTY, VIOLENT, WEAPONS, DRUG, SEX, PUBLIC_ORDER, OTHER = \(([^)]*)\)",
                      src).group(1)
    consts = dict(zip(("PROPERTY", "VIOLENT", "WEAPONS", "DRUG", "SEX", "PUBLIC_ORDER", "OTHER"),
                      re.findall(r'"([^"]+)"', names), strict=True))
    cats: dict[str, set[str]] = {}
    for crime, const in re.findall(r'\("([^"]+)",\s*([A-Z_]+)\)', src):
        cats.setdefault(crime, set()).add(consts[const])
    rollups = re.search(r"ROLLUPS = \{([^}]*)\}", src).group(1)
    rolled = {consts[c] for c in re.findall(r":\s*([A-Z_]+)", rollups)}
    return src, cats, rolled


def test_targets_match_the_airflow_taxonomy():
    src, _, rolled = _taxonomy()
    block = re.search(r"FORECAST_CRIME_TYPES[^=]*=\s*\(([^)]*)\)", src, re.DOTALL).group(1)
    assert set(re.findall(r'"([^"]+)"', block)) == set(forecast_slots.FORECAST_CRIME_TYPES)
    assert rolled == set(forecast_slots.FORECAST_CATEGORIES)
    assert re.search(r"MAX_HORIZON\s*=\s*150", (TAXONOMY.parent / "gold_ml/studio.py").read_text())


def test_every_rollup_explanation_matches_the_taxonomy():
    """Each catalog crime type without its own forecast is explained exactly as the taxonomy
    files it: counted in a rollup category, in a category with no rollup (Rape, Sex Crimes:
    Sex offense), or not described at all when the taxonomy doesn't name it."""
    _, cats, rolled = _taxonomy()
    unforecast = [t for t in resolve.CRIME_TYPES if t not in forecast_slots.FORECAST_CRIME_TYPES]
    for crime in unforecast:
        found = cats.get(crime)
        if not found:
            assert crime not in forecast_slots.COUNTED_IN, crime
            assert crime not in forecast_slots.IN_NO_CATEGORY_FORECAST, crime
            continue
        assert len(found) == 1, (crime, found)  # one category per type name
        (category,) = found
        if category in rolled:
            assert forecast_slots.COUNTED_IN.get(crime) == category, crime
            assert crime not in forecast_slots.IN_NO_CATEGORY_FORECAST
        else:
            assert crime not in forecast_slots.COUNTED_IN, crime
            assert forecast_slots.IN_NO_CATEGORY_FORECAST.get(crime) == category, crime
    for crime, category in {**forecast_slots.COUNTED_IN,
                            **forecast_slots.IN_NO_CATEGORY_FORECAST}.items():
        assert cats.get(crime) == {category}, crime  # nothing claimed beyond the taxonomy
    assert forecast_slots.COUNTED_IN.get("Rape") is None  # Rape is a sex offense, not Violent
    assert cats["Rape"] == {"Sex offense"} and "Sex offense" not in rolled


EXPLAINED = sorted({**forecast_slots.COUNTED_IN, **forecast_slots.IN_NO_CATEGORY_FORECAST})


@pytest.mark.parametrize("crime", EXPLAINED)
async def test_an_unforecast_offense_is_explained_and_never_substituted(chat, crime):
    await chat.say(f"forecast {crime} in Queens",
                   {"intent": "forecast", "crime_types": [crime], "places": ["Queens"]})
    asked_without_cost(chat)
    text = chat.out["answer"]
    assert chat.slots["reason"] == "unsupported_crime_type"
    assert chat.slots["rejected_types"] == [crime]
    assert chat.slots["plan"]["crime_types"] == []  # no category put in its place
    if crime in forecast_slots.COUNTED_IN:
        assert f"{crime} complaints are counted in the {forecast_slots.COUNTED_IN[crime]} category" \
            in text
    else:
        assert f"{crime} complaints are in no category forecast" in text
        assert "counted in the" not in text


@pytest.mark.parametrize(("crime", "category"), [("Murder", "Violent"), ("Rape", None),
                                                 ("Kidnapping", "Violent")])
async def test_named_offenses_get_their_taxonomy_explanation(chat, crime, category):
    await chat.say(f"{crime} prediction", {"intent": "forecast", "crime_types": [crime]})
    text = chat.out["answer"]
    if category:
        assert f"{crime} complaints are counted in the {category} category" in text
    else:
        assert "Violent category" not in text and "in no category forecast" in text
    assert chat.slots["missing"] == ["crime_type", "area"]


# ── category disambiguation ──


@pytest.mark.parametrize(("reply", "expected"), [
    ("drug category", ["Drug"]),
    ("the drugs category", ["Drug"]),
    ("weapons category", ["Weapons"]),
    ("weapon rollup", ["Weapons"]),
    ("categoría de drogas", ["Drug"]),
    ("dangerous drugs", ["Dangerous Drugs"]),
    ("Dangerous Weapons", ["Dangerous Weapons"]),
    ("drugs", ["Dangerous Drugs"]),
    ("weapons", ["Dangerous Weapons"]),
])
async def test_category_words_select_the_rollup_and_crime_types_stay(chat, reply, expected):
    await chat.say(*ROBBERY)
    await chat.say(reply)
    assert chat.planned == 0 and chat.plan["crime_types"] == expected
    await chat.say("Queens")
    assert chat.out["outcome"] == "answered" and chat.queried[0][2] == tuple(expected)


@pytest.mark.parametrize(("message", "planned", "expected"), [
    ("Forecast the drug category in Queens", ["Dangerous Drugs"], ["Drug"]),
    ("Forecast the weapons category in Queens", ["Dangerous Weapons"], ["Weapons"]),
    ("Forecast dangerous drugs in Queens", ["Dangerous Drugs"], ["Dangerous Drugs"]),
    ("Forecast dangerous weapons in Queens", ["Dangerous Weapons"], ["Dangerous Weapons"]),
])
async def test_category_disambiguation_on_the_planner_path(chat, message, planned, expected):
    await chat.say(message, {"intent": "forecast", "crime_types": planned, "places": ["Queens"]})
    assert chat.out["outcome"] == "answered"
    assert chat.plan["crime_types"] == expected and chat.queried[0][2] == tuple(expected)


# ── recovery from an unsupported target ──


async def test_recovery_murder_then_violent_then_queens(chat):
    await chat.say(*MURDER_ML)
    asked_without_cost(chat)
    assert chat.slots["reason"] == "unsupported_crime_type"
    assert chat.slots["missing"] == ["crime_type", "area"]
    assert chat.slots["defaulted"] == ["period"]
    assert "Murder complaints are counted in the Violent category" in chat.out["answer"]
    assert "Which of these should I forecast, and for which area" in chat.out["answer"]
    assert chat.plan["crime_types"] == ["Murder"]  # what was asked; not substituted

    await chat.say("violent")
    asked_without_cost(chat)
    assert chat.planned == 0 and chat.plan["intent"] == "forecast"
    assert chat.out["follow_up"] == ["crime_types"]  # only the crime type was filled
    assert chat.plan["crime_types"] == ["Violent"] and chat.slots["rejected_types"] == []
    assert chat.slots["reason"] == "missing_required_slot"
    assert chat.slots["missing"] == ["area"] and chat.slots["defaulted"] == ["period"]
    assert chat.window == NEXT_7 and chat.area_names() == []
    assert "next 7 days (2026-12-18 to 2026-12-24)" in chat.out["answer"]

    await chat.say("Queens")
    assert chat.planned == 0 and chat.out["outcome"] == "answered"
    assert chat.out["follow_up"] == ["places"]
    assert chat.queried == [("by_type", "Queens", ("Violent",), dt.date(2026, 12, 18),
                             dt.date(2026, 12, 24))]  # exactly one forecast query
    assert chat.slots["missing"] == [] and chat.slots["defaulted"] == ["period"]
    assert chat.slots["period_defaulted"] is True
    assert any(c.startswith("No period was named, so this uses the next 7 days "
                            "(2026-12-18 to 2026-12-24)") for c in chat.out["caveats"])
    assert chat.planner_calls == 1 and chat.answer_calls == chat.answered


async def test_forecast_coverage_with_no_rows_does_not_crash(monkeypatch):
    import contextlib

    @contextlib.asynccontextmanager
    async def connection(_db=None):
        yield None

    async def fetch(*a, **k):
        return ["first", "last"], [{"first": None, "last": None}], False

    monkeypatch.setattr(agent.forecast, "connection", connection)
    monkeypatch.setattr(agent.forecast, "fetch", fetch)
    assert await agent.forecast.forecast_coverage() == (None, None)


async def test_readiness_reports_forecast_freshness_without_gating(monkeypatch):
    async def stale():
        return {"neighborhood": Coverage(FIRST, dt.date(2026, 12, 10), dt.date(2026, 9, 30))}

    monkeypatch.setattr(agent, "today_ny", lambda: TODAY)
    monkeypatch.setattr(agent.forecast, "total_coverage", stale)
    monkeypatch.setattr(agent.forecast, "type_coverage", stale)
    status = await agent.forecast_status()
    assert status == {"status": "stale", "through": "2026-12-10", "days_ahead": -7,
                      "model_data_through": "2026-09-30"}

    async def broken():
        raise OSError("down")

    monkeypatch.setattr(agent.forecast, "total_coverage", broken)
    assert await agent.forecast_status() == {"status": "unknown"}


async def test_a_privacy_request_keeps_no_forecast_state(chat):
    await chat.say("Forecast robberies at John Smith's home address",
                   {"intent": "forecast", "crime_types": ["Robbery"]})
    assert chat.out["route"] == "clarify" and chat.queried == []
    assert chat.slots == {}


async def test_a_cleared_request_is_not_rebuilt_from_an_older_forecast(chat):
    await chat.say("Forecast robberies in Brooklyn tomorrow",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Brooklyn"]})
    assert chat.out["outcome"] == "answered"  # `last` now holds this forecast
    await chat.say("What is a felony?", {"intent": "definition"})
    assert chat.slots == {}
    await chat.say("Queens", {"intent": "data", "places": ["Queens"],
                              "clarification": "What would you like to know about Queens?"})
    assert chat.planned == 1 and chat.out["route"] == "clarify" and chat.queried == []


async def test_mixed_area_types_use_the_coverage_of_the_area_that_has_it(chat, monkeypatch):
    async def coverage():
        return {"precinct": Coverage(FIRST, LAST, dt.date(2026, 9, 30), TARGETS)}

    monkeypatch.setattr(agent.forecast, "type_coverage", coverage)
    await chat.say("Forecast robberies in Brooklyn and the 75th Precinct",
                   {"intent": "forecast", "crime_types": ["Robbery"],
                    "places": ["Brooklyn", "75th Precinct"]})
    assert chat.out["outcome"] == "answered"
    assert [q[1] for q in chat.queried] == ["75th Precinct"]
    assert any("No forecast rows for: Brooklyn" in c for c in chat.out["caveats"])


@pytest.mark.usefixtures("model_writes")
async def test_forecast_answers_rejected_twice_log_fingerprints_without_content(
        chat, monkeypatch, caplog):
    """PR #26's diagnostics on a forecast answer: both rejected attempts are fingerprinted, and
    neither the fingerprints nor any other log line carries the question, the answer, places,
    crime types, dates or row values."""
    # Written answers only (a forecast answer is otherwise written by code, with no attempts).
    monkeypatch.setattr(agent.forecast_answer, "compose", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics",
        max_query_attempts=3, answer_diagnostics=True))

    async def unbound(_system, user):
        chat.answer_calls += 1
        if agent._diagnostics_on():
            agent.diagnostics.contract_stage_var.set("meta_ok")
        # the forecast's own small figures, unclaimed: each one needs a claim
        return "Queens should see 4.0 robberies on 2026-12-18 (2.0 to 6.0).", {"claims": []}, []

    monkeypatch.setattr(agent, "_write", unbound)
    caplog.set_level(logging.DEBUG)
    await chat.say("Forecast robberies in Queens tomorrow",
                   {"intent": "forecast", "crime_types": ["Robbery"], "places": ["Queens"]})
    assert chat.out["outcome"] == "answered" and chat.answered == 2  # no extra model call
    assert chat.out["validation"]["status"] == "data_only"
    lines = [r.getMessage() for r in caplog.records]
    prints = [m for m in lines if "validation fingerprint" in m]
    assert len(prints) == 2 and all("unavailable" not in m for m in prints)
    assert all('"problem":"unbound"' in m for m in prints)  # 4.0, 2.0 and 6.0 each rejected
    assert chat.out["answer"] == agent.data_only_answer(agent.build_evidence(chat.out))
    text = "\n".join(lines)
    for private in ("Queens", "robber", "Robbery", "Forecast robberies", "2026-12-18",
                    "4.0", "2.0", "6.0", "should see", "SELECT", "studio_area_snapshot"):
        assert private.lower() not in text.lower(), private
