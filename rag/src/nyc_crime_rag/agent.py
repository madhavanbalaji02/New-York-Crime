"""The LangGraph agent: plan -> route -> specialist -> answer (DESIGN.md sections 3-5).

LLM calls per question: plan (1) + answer (1, or 2 when the first is rejected). No model writes
a query: routing, place resolution, retrieval, SQL, guards, forecasts and chart assembly
are code. Progress, tables, charts, queries and answer tokens are pushed to the API layer with LangGraph's stream writer as custom events.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as dt
import json
import logging
import re
import string
import time
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from pydantic import Field, field_validator

from nyc_crime_rag import (
    agree,
    answer_cache,
    contract,
    counted,
    diagnostics,
    factual,
    filters,
    forecast_answer,
    forecast_slots,
    labels,
    limits,
    llm,
    prompts,
    quant,
    resolve,
    response,
    safety,
    scope,
    semantic,
    standing,
)
from nyc_crime_rag import constraints as constraints_mod
from nyc_crime_rag import updates as state_updates
from nyc_crime_rag.charts import build_chart, chart_title
from nyc_crime_rag.compiler import (
    UNRECORDED,
    Clarify,
    Unsupported,
    comparison_windows,
    compile_plan,
    plan_period,
)
from nyc_crime_rag.config import settings, today_ny, window_start
from nyc_crime_rag.constraints import Constraint
from nyc_crime_rag.evidence import Evidence, data_only_answer, validate_answer
from nyc_crime_rag.knowledge.lookup import _match as _lookup_match
from nyc_crime_rag.knowledge.lookup import aresolve_place
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics, semantics_for
from nyc_crime_rag.metrics import summarize as metric_summary
from nyc_crime_rag.observability import metrics as turn_metrics
from nyc_crime_rag.observability import problem_kinds, stage
from nyc_crime_rag.tools import forecast, neighbors, postgres, retrieval
from nyc_crime_rag.tools import places as place_tools
from nyc_crime_rag.tools.guards import (
    InvalidQuery,
    check_sql,
    strip_locations,
)
from nyc_crime_rag.tools.neo4j_mcp import CypherError, GraphUnavailable, read_cypher

log = logging.getLogger(__name__)
# Shootings are their own dataset (shooting_incidents, SQL only). Complaints have no shooting
# type, and the closest ones (Dangerous Weapons, Felony Assault) count something else, so a
# question about shootings or people shot always goes to that table, whatever the planner said.
_SHOOTING = re.compile(r"\bshoot|\bshot\b|\bgunfire\b|\bgunshot", re.IGNORECASE)
# The planner sometimes says "no chart" unprompted (gpt-oss-20b did); honour it only when the
# message actually asks for no chart.
_NO_CHART = re.compile(r"\b(no|without( a| any)?|skip( the)?|don'?t (show|need|want)( a| the)?)"
                       r"\s+(chart|graph|plot|visual)", re.IGNORECASE)
# Neo4j's wording when a query outlasts the transaction time limit.

Intent = Literal["data", "forecast", "visit", "definition", "greeting", "off_topic"]


class Plan(semantic.SemanticFields):
    standalone_question: str
    intent: Intent
    places: list[str] = Field(default_factory=list)
    buildings: list[str] = Field(default_factory=list)
    time_start: str | None = None
    time_end: str | None = None
    crime_types: list[str] = Field(default_factory=list)
    about_arrests: bool = False
    about_people: bool = False
    other_dataset: bool = False  # shootings or subway ridership: Postgres only
    wants_chart: Literal["auto", "yes", "no"] = "auto"
    refers_to_previous_result: bool = False
    constraints: list[Constraint] = Field(default_factory=list)  # which words ask for what (constraints.py)
    updates: list[state_updates.ConstraintUpdate] = Field(default_factory=list)  # a follow-up's operations (updates.py)
    reason: str = ""

    @field_validator("updates", mode="before")
    @classmethod
    def _well_formed(cls, raw: object) -> list:
        """A malformed operation is no vote. It must not fail the turn, and it must not pass either."""
        return state_updates.parse([u.model_dump() if isinstance(u, state_updates.ConstraintUpdate) else u for u in raw] if isinstance(raw, list) else raw)


class Turn(TypedDict, total=False):
    question: str
    standalone_question: str
    route: str
    language: str
    query: str
    row_count: int
    answer: str


class State(TypedDict, total=False):
    # input (per run)
    message: str
    filters: dict | None  # a changed set of filters (filters.State) instead of a message: no planner
    filtered: dict | None  # the same, for the steps after the plan
    # persisted across turns (checkpointer)
    turns: list[Turn]
    # per run
    plan: dict
    period_note: str | None  # how a relative period was read ("'last year' was read as ...")
    route: str  # graph | compiled | forecast | pattern | safety | knowledge | clarify | none
    places: list[dict]  # resolve_place results
    unresolved_places: list[str]
    context: dict  # data_through, window_start, ...
    examples: list[dict]
    glossary: list[dict]
    profiles: list[dict]
    language: str | None  # cypher | sql | forecast
    query: str | None
    columns: list[str]
    rows: list[dict]
    truncated: bool
    attempts: int
    error: str | None
    outcome: str
    answer: str
    chart: dict | None
    # The result did not have the shape the plan asks for: no answer is written from it.
    contract_violation: bool
    visit: dict | None  # unused (the former visit route); kept for stored conversations
    pattern: dict | None  # pattern route: area, landmark, weekday, dates, days, rows
    # persisted: the choice a personal-safety limitation left open (safety.notice): the place
    # as typed, the date, the weekday, and the candidate dates while they conflict. Written by
    # api.py (the limitation is code, outside the graph) and cleared by the next committed turn.
    safety_pending: dict
    # persisted: the previous turn's structured plan, resolved entities and query, so a
    # follow-up modifies it deterministically instead of re-reading a shortened answer
    last: dict
    # persisted: the last question that got no figure because of a limit nothing here can apply:
    # its plan, places and those limits, so that the next message ("what about Queens?") keeps
    # them until one is removed ("without that") or replaced. Empty once a question is answered.
    open: dict
    # per run
    declined: list[dict]  # the limits this turn could not apply (limits.Declined)
    agreed: dict | None  # a follow-up's validated state (agree.py), which the query must match
    alternative: dict | None  # the wider area offered beside a refusal, never used unasked
    let_go: list[str]  # places the message names only to replace or remove them (updates.py)
    follow_up: list[str]  # fields a follow-up changed (empty: not a follow-up)
    reuse_places: bool
    semantics: dict  # ResultSemantics.as_dict() of the result
    params: dict  # bound query parameters (compiled path)
    sql: str | None  # the compiled statement before its values are written in
    description: dict  # exact parameters of a compiled query
    validation: dict  # {"status": passed | regenerated | data_only, "problems": [...]}
    caveats: list[str]
    # persisted: a forecast request's slots (crime type, area, window) as structured state,
    # pending while one is missing; a short reply fills or replaces only the slot it names
    # (forecast_slots.py). Empty when the conversation moved on to something else. Written
    # ONLY by the answer node, from turn_slots, when the turn ends in a committing outcome
    # (COMMIT_OUTCOMES): a turn that fails, is cancelled or ends in an error never changes it.
    forecast_slots: dict
    # per run: the slots this turn proposes (read by route and the forecast analyst)
    turn_slots: dict
    # per run: places already resolved for this turn (a forecast slot reply), or None
    preset_places: list[dict] | None
    # per run: the quantitative parts the message asks for (quant.Request.as_dict()), their
    # typed results and the enumerated outcome per part
    quant: dict
    quant_clarify: bool  # arithmetic asked for with no forecast in the conversation
    forecast_exact: list[dict]  # per row: full-precision point value and training cutoff
    derived: list[dict]
    lineage: list[dict]
    evaluation: list[dict]
    partial_note: str | None
    parts: dict


def emit(event: str, data: Any) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # a node called outside a graph run (unit tests): nothing to stream to
        return
    writer({"event": event, "data": data})


def emit_public(event: str, data: Any) -> None:
    """An event built from words of the plan: rebuilt from its public fields first."""
    if shown := response.public_event({"event": event, "data": data}):
        emit(event, shown["data"])


# ── context ──────────────────────────────────────────────────────────────────────────────

_ctx_cache: tuple[float, dict] | None = None


async def data_context() -> dict:
    """Latest data dates and the dataset version, cached for 10 minutes.

    PostgreSQL is the default source, so its latest complaint date is `data_through`. The
    graph's latest date is read separately: when it lags (the graph sync hasn't run since the
    last load) answers from the graph say so, and the readiness check reports it.
    """
    global _ctx_cache
    if _ctx_cache and time.time() - _ctx_cache[0] < 600:
        return _ctx_cache[1]
    graph_latest = None
    try:
        rows = await read_cypher("MATCH (d:Date) RETURN toString(max(d.date)) AS latest")
        graph_latest = dt.date.fromisoformat(rows[0]["latest"])
    except (GraphUnavailable, CypherError, KeyError, IndexError, TypeError, ValueError):
        graph_latest = None
    pg_latest = week = None
    try:
        pg_latest = await postgres.latest_data_date()
        week = await postgres.latest_compstat_week()
    except Exception as exc:  # noqa: BLE001 - fall back to the graph's date
        log.warning("latest data date from Postgres failed: %s", type(exc).__name__)
    latest = pg_latest or graph_latest or today_ny()
    ctx = {"today": today_ny().isoformat(), "data_through": latest.isoformat(),
           "data_through_year": latest.year, "latest_full_year": latest.year - 1,
           "window_start": window_start().isoformat(), "graph_ok": graph_latest is not None,
           "graph_through": graph_latest.isoformat() if graph_latest else None,
           "graph_stale": bool(graph_latest and pg_latest and graph_latest < pg_latest),
           "dataset_version": dataset_version(pg_latest, graph_latest, week)}
    _ctx_cache = (time.time(), ctx)
    return ctx


def dataset_version(pg_latest: dt.date | None, graph_latest: dt.date | None, week: dt.date | None = None) -> str:
    """Identifies the data a result came from; part of every cache key."""
    # CompStat is loaded on its own day: without its week here, a stored answer would hide a new one.
    return f"pg:{pg_latest or 'na'};graph:{graph_latest or 'na'}" + (f";compstat:{week}" if week else "")


def _history(turns: list[Turn], include_queries: bool = True) -> str:
    """sql_chatbot's formatHistory() layout, oldest first."""
    out = []
    for i, t in enumerate(turns, 1):
        lines = [f"Turn {i}", f"User asked: {t.get('question', '')}"]
        if t.get("standalone_question") and t["standalone_question"] != t.get("question"):
            lines.append(f"Interpreted as: {t['standalone_question']}")
        if include_queries and t.get("query"):
            label = "SQL used" if t.get("language") == "sql" else "Query used"
            lines.append(f"{label}:\n{t['query']}")
        if t.get("answer") and not response.leak(t["answer"]):
            lines.append(f"Answer given: {t['answer']}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


# ── ① plan ───────────────────────────────────────────────────────────────────────────────


_RESET = {
    # per-run fields (the checkpointer keeps the previous run's values)
    "places": [], "unresolved_places": [], "examples": [], "glossary": [], "profiles": [],
    "language": None, "query": None, "columns": [], "rows": [], "truncated": False,
    "attempts": 0, "error": None, "outcome": "", "answer": "", "chart": None,
    "contract_violation": False, "agreed": None,
    "visit": None, "pattern": None, "semantics": {}, "params": {}, "sql": None, "description": {},
    "validation": {}, "caveats": [], "preset_places": None,
    "quant": {}, "quant_clarify": False, "forecast_exact": [], "derived": [], "lineage": [],
    "evaluation": [], "partial_note": None, "parts": {}, "let_go": [], "declined": [], "alternative": None,
    "filters": None, "filtered": None,
}

# Outcomes that commit the turn's proposed conversation state (forecast_slots, last). Every
# other ending (query_error, no_valid_query, an exception, a rate limit, a cancellation) keeps
# the previous committed state exactly: a failed turn never replaces a successful plan.
COMMIT_OUTCOMES = ("answered", "clarify", "unavailable", "off_topic")


async def _lookup_area(name: str) -> dict:
    """One NYC area by name (no model call): the slot reader's place lookup."""
    try:
        return await aresolve_place(read_cypher, name)
    except (GraphUnavailable, CypherError):
        return {"primary": None}


def _forecast_question(slots: dict) -> str:
    """A standalone question written from the slots (history and retrieval; no prose read)."""
    plan = slots.get("plan") or {}
    target = ", ".join(plan.get("crime_types") or []) or "all reported complaints"
    where = ("New York City" if slots.get("citywide") else
             ", ".join(p["primary"]["name"] for p in slots.get("places") or []
                       if p.get("primary")) or "an area not yet chosen")
    when = (f" from {plan['time_start']} to {plan['time_end']}"
            if plan.get("time_start") and plan.get("time_end") else "")
    return f"Forecast of {target} for {where}{when}"


async def _slot_reply_turn(state: State, ctx: dict, slots: dict,
                           reply: forecast_slots.Reply, today: dt.date) -> dict:
    """A short reply to a forecast: the stored request with only the named slots replaced.
    No planner call."""
    message = state["message"]
    merged, changed = forecast_slots.apply(slots, reply, today)
    if forecast_slots.spanish(message):
        merged["language"] = "es"
    plan = semantic.normalize({**semantic.SemanticFields().model_dump(), **merged["plan"],
                               "intent": "forecast", "clarification": None}, message)
    plan["standalone_question"] = _forecast_question({**merged, "plan": plan})
    merged["plan"] = plan
    note = (f"'{reply.window.phrase}' was read as {reply.window.start} to {reply.window.end}."
            if reply.window else None)
    log.info("forecast slot reply: changed %s", changed or "nothing")
    turn_metrics().set(follow_up=bool(changed), forecast_slot_reply=True,
                       dataset_version=ctx.get("dataset_version"))
    return {**_RESET, "plan": plan, "context": ctx, "follow_up": changed,
            "reuse_places": False, "period_note": note, "turn_slots": merged,
            "preset_places": list(merged.get("places") or []),
            "quant": quant.read(message).as_dict()}


def _arithmetic_turn(ctx: dict, prior: dict | None, req: quant.Request,
                     committed: dict | None = None) -> dict:
    """Arithmetic on the forecast already shown ("those seven point forecasts"): the stored
    typed forecast request re-run exactly (area, crime type, dates, period source), never the
    previous answer's prose; with no forecast in the conversation, a clarification. No planner
    call either way."""
    if not prior or prior.get("status") != "complete" or not (prior.get("plan") or {}).get(
            "time_start"):
        plan = {**semantic.SemanticFields().model_dump(), "intent": "forecast",
                "standalone_question": "Arithmetic on a forecast", "places": [],
                "crime_types": [], "clarification": quant.NO_FORECAST_TEXT}
        log.info("arithmetic follow-up without a forecast: clarification")
        # The committed slots are proposed unchanged: a pending forecast request survives.
        return {**_RESET, "plan": plan, "context": ctx, "follow_up": [], "reuse_places": False,
                "period_note": None, "turn_slots": dict(committed or {}),
                "quant": req.as_dict(), "quant_clarify": True}
    slots = {**prior, "plan": dict(prior["plan"])}
    plan = {**semantic.SemanticFields().model_dump(), **slots["plan"], "intent": "forecast",
            "clarification": None}
    plan["standalone_question"] = _forecast_question({**slots, "plan": plan})
    slots["plan"] = {k: v for k, v in plan.items() if k != "clarification"}
    log.info("arithmetic follow-up on the stored forecast: %s", req.aggregations)
    turn_metrics().set(follow_up=True, dataset_version=ctx.get("dataset_version"))
    return {**_RESET, "plan": plan, "context": ctx, "follow_up": ["aggregations"],
            "reuse_places": False, "period_note": None, "turn_slots": slots,
            "preset_places": list(slots.get("places") or []), "quant": req.as_dict()}


def _forecast_request(planned: dict, message: str, today: dt.date, pending: dict,
                      clarification: str | None, follow_up: bool = False,
                      ) -> tuple[dict, dict, list[dict] | None, str | None]:
    """A planned forecast as slots: the period read from the user's words only (never the
    planner's dates), the planner's own slot questions dropped (the gate asks), a pending
    request's slots kept when this message doesn't name them; a follow-up to an answered
    forecast keeps its period. -> (plan, slots, preset places, period note)."""
    plan = dict(planned)
    if not clarification:
        plan["clarification"] = None  # the gate asks for missing slots, with fixed text
    if plan.get("crime_types"):
        # "the drug category" is the Drug rollup even when the planner said Dangerous Drugs
        plan["crime_types"] = forecast_slots.category_override(message, plan["crime_types"])
    note = None
    window = forecast_slots.explicit_window(message, today)
    if window:
        note = f"'{window.phrase}' was read as {window.start} to {window.end}."
    citywide = bool(forecast_slots._CITYWIDE.search(message)) and not plan.get("places")
    pending_types = pending.get("status") == "pending" and (pending.get("plan") or {}).get(
        "crime_types")
    # With a crime type already asked for, a bare "total" is a sum, not all crimes.
    all_crimes = (forecast_slots.names_all_crimes if pending_types
                  else forecast_slots.asks_all_crimes)(message)
    preset = None
    rejected: list[str] = []
    if pending.get("status") == "pending":
        prev = pending.get("plan") or {}
        if not plan.get("crime_types") and not all_crimes:
            plan["crime_types"] = list(prev.get("crime_types") or [])
            rejected = list(pending.get("rejected_types") or [])
        if not plan.get("places") and not citywide:
            preset = list(pending.get("places") or [])
            citywide = bool(pending.get("citywide"))
            plan["places"] = [p.get("mentioned") for p in preset]
    prior = pending if pending.get("status") == "pending" or (
        follow_up and pending.get("status") == "complete") else None
    plan["time_start"], plan["time_end"], source = forecast_slots.resolve_period(
        plan, window, prior, today)
    slots = {"status": "draft", "plan": plan, "places": preset or [], "citywide": citywide,
             "all_crimes": all_crimes or not plan.get("crime_types"),
             "rejected_types": rejected, "period_source": source,
             "period_defaulted": source == forecast_slots.PERIOD_DEFAULT, "ambiguous": None,
             "asks_method": bool(forecast_slots.ML_WORDS.search(message)) or bool(
                 pending.get("asks_method") and pending.get("status") == "pending"),
             "language": "es" if forecast_slots.spanish(message) else "en"}
    return plan, slots, preset, note


def _explicit_plan(explicit: forecast_slots.Explicit) -> Plan:
    """The plan of an explicit forecast request, written by code from its typed slots. The
    period is the user's own (it is read again from the message by _forecast_request)."""
    slots = {"plan": {"crime_types": [explicit.crime_type],
                      "time_start": explicit.window.start.isoformat(),
                      "time_end": explicit.window.end.isoformat()},
             "places": [explicit.place]}
    return Plan(standalone_question=_forecast_question(slots), intent="forecast",
                places=[explicit.place["mentioned"]], crime_types=[explicit.crime_type],
                time_start=explicit.window.start.isoformat(),
                time_end=explicit.window.end.isoformat(),
                reason="explicit forecast request (planned by code)")


async def plan_node(state: State) -> dict:
    if state.get("filters"):
        return await _filter_turn(state)
    emit("status", {"step": "planning"})
    if safety.personal_safety_request(state["message"]):
        # api.chat answers these before the graph; the same rule holds here: no model, no query.
        return {**_RESET, "plan": {"intent": "visit", "safety_notice": True,
                                   "standalone_question": "", "places": [], "buildings": [],
                                   "wants_chart": "no"},
                "context": {}, "follow_up": [], "reuse_places": False, "period_note": None,
                "turn_slots": {}, "preset_places": None, "quant": {}}
    ctx = await data_context()
    today = resolve.today_nyc()
    slots = state.get("forecast_slots")
    if slots is None:  # never set in this thread (e.g. an answer replayed from the cache)
        slots = forecast_slots.from_last(state.get("last"))
    req = quant.read(state["message"])
    # "except Manhattan", "only in the subway": never read by the code-only shortcuts below.
    limited = scope.needs_planner(state["message"])
    if not limited and quant.is_arithmetic_follow_up(
            state["message"], req, bool(forecast_slots.explicit_window(state["message"], today)),
            forecast_slots.names_past_period(state["message"], today)):
        prior = slots if (slots or {}).get("status") == "complete" else \
            forecast_slots.from_last(state.get("last"))
        if quant.refers_to_rows_shown(state["message"]) and (
                prior.get("status") == "complete" or quant.mentions_forecast(state["message"])):
            # Arithmetic on the forecast shown, or (no forecast yet) a clarification. Anything
            # else ("the average of these neighborhoods") is an ordinary question.
            return _arithmetic_turn(ctx, prior, req, state.get("forecast_slots"))
    if not limited and (slots or {}).get("status") == "complete" and quant.is_bare_arithmetic(
            state["message"], req):
        return _arithmetic_turn(ctx, slots, req, state.get("forecast_slots"))
    if slots and not limited:
        # A reply to a forecast ("murder", "Brooklyn", "next week"): read without the planner.
        reply = await forecast_slots.read_reply(state["message"], today, _lookup_area)
        if reply is not None:
            return await _slot_reply_turn(state, ctx, slots, reply, today)
    # A forecast request that names every slot itself (one supported crime type, one numbered
    # area, one date range) is planned by code; anything else goes to the planner model.
    if (waiting := state.get("open") or {}) and (resumed := _without_limits(ctx, waiting, state["message"])):
        return resumed
    explicit = None if limited else await forecast_slots.explicit_request(
        state["message"], today, _lookup_area)
    if explicit is not None:
        plan = _explicit_plan(explicit)
        log.info("explicit forecast request: planned without the planner model")
        turn_metrics().set(planner="deterministic")
    else:
        turns = state.get("turns", [])[-settings().history_turns:]
        system = prompts.PLAN_SYSTEM.format(**ctx)
        user = (f"Conversation so far:\n{_history(turns)}\n\n" if turns else "") + \
            f"Latest message: {state['message']}"
        model = llm.chat_model("low").with_structured_output(Plan, method="json_schema",
                                                             strict=True)
        with stage("planner"):
            plan = await llm.invoke(model, [SystemMessage(system), HumanMessage(user)])
            turn_metrics().llm_calls += 1
        turn_metrics().set(planner="model")
        if plan.clarification:  # that a question is needed, never the planner's own words for it
            plan.clarification = standing.question(safety.language(state["message"]))
    if plan.wants_chart == "no" and not _NO_CHART.search(state["message"]):
        plan.wants_chart = "auto"
    if plan.intent == "data" and not plan.other_dataset and (
            _SHOOTING.search(plan.standalone_question) or _SHOOTING.search(state["message"])):
        log.info("shooting question: routed to the shootings table")
        plan.other_dataset = True
    message = state["message"]
    planned = semantic.normalize(plan.model_dump(), message)
    if planned.get("intent") == "data" and forecast_slots.is_forecast_request(message) and \
            not planned.get("other_dataset") and \
            not forecast_slots.names_past_period(message, today):
        # "murder prediction", "forecast robberies": a forecast whatever the planner said
        planned = semantic.normalize({**planned, "intent": "forecast"}, message)
    # The crime type the user named, whatever the planner made of it.
    planned, ask_type = forecast_slots.keep_named_type(planned, message, today)
    # Deterministic resolution and validation: relative periods in New York time, catalog
    # crime types, borough aliases, ranking direction, allowlists (see resolve.py).
    last = state.get("last") or {}
    previous, had = last.get("semantic"), list(last.get("places") or [])
    change = state_updates.read(previous, message, plan.updates) if agree.MODE != "B" and previous and not waiting and planned.get("intent") == "data" and not counted.only_demographics(message) else None
    if waiting:  # the last question got no figure: its limits still stand
        previous, had = waiting.get("plan"), list(waiting.get("places") or [])
    raw = planned
    checked = resolve.check_plan(planned, message, ctx, today, before=_names(had))
    planned, period_note, clarification = checked.plan, checked.period_note, checked.clarification
    clarification = clarification or ask_type
    changed: list[str] = []
    reuse_places = False
    follow_up = semantic.is_follow_up(message, planned, previous) or bool(
        waiting and planned.get("intent") == "data" == (previous or {}).get("intent") and not limits.names_subject(message))
    shown, which = (None, None) if waiting or planned.get("intent") != "data" else scope.shown_rows(last.get("shown"), message)
    follow_up = follow_up or bool(previous and (shown or which))
    if agree.MODE == "C" and previous and not waiting and planned.get("intent") == "data" and agree.applies(previous, message):
        # An operation on the question before, or that very question again for a message that asks no question of its own.
        follow_up = follow_up or bool(plan.updates) or agree.state(plan.model_dump()) == agree.state(previous) and not limits.names_subject(message)
    if change:
        return _updated(ctx, previous, had, change, message)
    told = bool(follow_up and previous and not waiting and not shown and not which and planned.get("intent") == "data" and (
        state_updates.describes(previous, message)
        or (state_updates.instructs(message) or state_updates.edits(previous, message)) and not counted.only_demographics(message)) and not semantic._COMPLETED.search(message))  # those two have readers of their own
    keep = limits.still_open(waiting.get("limits") or [], message) if follow_up else []
    if follow_up:
        # The merged plan is checked below: a question about the planner's own reading of a
        # fragment ("What about the 75th?") is not one for the user.
        data = planned.get("intent") == "data"
        if data and not resolve.privacy_request(message):
            clarification = raw.get("clarification")
        period, period_question = None, None
        if data:
            period, note, period_question = resolve.follow_up_period(
                previous, message, dt.date.fromisoformat(str(ctx["data_through"])), today)
            period_note = note if period else period_note
        fragment = raw if data and checked.clarification else planned
        planned, changed = semantic.merge_follow_up(previous, fragment, message,
                                                    types_in=resolve.crime_types_in_text, period=period)
        ask = None
        if data:
            top, ask = scope.shown_area(previous, last.get("top") if not waiting else None, message, fragment.get("places") or [])
            if shown or which:  # "those five", "the second one": rows of the list on the page
                kind, ask = last["shown"]["kind"], which
                ranks = len(shown or []) > 1 and (semantic._LOW.search(message) or semantic._HIGH.search(message))
                planned = {**planned, "places": list(shown or []), "buildings": [], "cut_places": [], "area_mode": "each", "top_n": None,
                           "dimensions": [d for d in planned.get("dimensions") or [] if d != kind],
                           "sort": ("asc" if semantic._LOW.search(message) else "desc") if ranks else None,
                           "metric": "count" if planned.get("metric") == "ranking" else planned.get("metric")}
                changed.append("places")
            elif top:  # "that borough": the one the ranking put first, not another ranking
                planned = {**planned, "places": [top["name"]], "buildings": [], "cut_places": [], "area_mode": "each",
                           "dimensions": [d for d in planned.get("dimensions") or [] if d != top["kind"]], "sort": None, "top_n": None,
                           "metric": "count" if planned.get("metric") == "ranking" else planned.get("metric")}
                changed.append("places")
            elif not ask and (both := scope.earlier_two(message, fragment.get("places") or [], [t.get("question", "") for t in state.get("turns", [])])):
                planned = {**planned, "places": both, "buildings": [], "cut_places": [], "area_mode": "each"}  # "compare the two"
                changed.append("places")
            elif not ask:
                planned, changed, ask = scope.follow_up(planned, previous, had, changed, message)
            ask = ask or period_question or counted.question(previous or {}, message, scope.spanish(message))
            band, no_band = limits.age_group(message)
            if band or no_band:
                planned["age_group"] = band
                changed.append("age_group")
        if data and not ask and not changed and not keep and not semantic.repeats(message) and not limits.unsupported(planned, message, raw.get("constraints") or []):
            ask = ("I couldn't tell what to change from the previous question. Please name the place, "
                   "the dates or the crime type you want.")
        planned = semantic.normalize(planned, message)
        again = resolve.check_plan(planned, message, ctx, today, follow_up=True)
        planned = again.plan
        if data and (counted.unclear(previous or {}, message) or counted.links(previous or {}, message)):
            # until the user says which, the records stay as they were
            planned |= {k: (previous or {}).get(k) for k in ("dataset", "about_arrests", "about_people", "role")}
        period_note = again.period_note or (period_note if "period" in changed else None)
        distrusted = data and told and not ask
        if distrusted:
            ask = ("I understood only part of that change, so I haven't applied it. Please name the part to change and "
                   "what it should be, for example the place, the year, the crime type, the sex or the age group.")
        clarification = clarification or ask or again.clarification
        reuse_places = "places" not in changed and bool(had)
        keep = [d for d in keep if not (d.kind == "period" and "period" in changed or d.kind == "place" and "places" in changed
                                        or d.kind == "age" and planned.get("age_group"))]
        if reuse_places and _spans_all(planned, changed, had, message):
            planned, reuse_places = {**planned, "places": []}, False
        log.info("follow-up: changed %s", changed or "nothing")
        if agree.MODE != "A" and data and previous and not waiting and not shown and not which and agree.applies(previous, message) and not (
                period_question or resolve.privacy_request(message) or safety.historical_pattern_request(message)
                or counted.question(previous, message, scope.spanish(message))):
            readable = not clarification or distrusted and not again.clarification and not raw.get("clarification")
            settled = agree.decide(previous, message, plan.model_dump(), plan.updates, planned if readable else None)
            log.info("follow-up: %s", settled.why)
            if settled.read:
                return {**_updated(ctx, previous, had, settled.read, message), "agreed": settled.state}
            clarification = None if settled.clear else clarification or settled.ask
    new_slots: dict = {}
    preset = None
    if planned.get("intent") == "forecast":
        planned, new_slots, preset, note = _forecast_request(
            planned, message, today, slots, clarification, follow_up=follow_up)
        period_note = note or period_note
        if preset is None and explicit is not None and \
                planned.get("places") == [explicit.place["mentioned"]]:
            preset = [explicit.place]  # resolved already: not looked up again
        if preset is not None:
            reuse_places = False
    if not follow_up and previous and not clarification:
        # "How many were there in 2023?": the area of the previous answer, never the whole city.
        kept, ask = scope.missing_reference(planned, had, message)
        clarification = ask
        if kept:
            preset = kept
            planned = {**planned, "places": list(_names(kept))}
            named = " and ".join(str((k.get("primary") or {}).get("name")) for k in kept)
            note = f"Read as still about {named}, from your previous question; say \"citywide\" for the whole city."
            period_note = " ".join(x for x in (period_note, note) if x)
    declined: list[limits.Declined] = []
    if planned.get("intent") == "data" and not safety.historical_pattern_request(message) and \
            not resolve.privacy_request(message):
        if follow_up:
            same = not {"dimensions", "time_grain"} & set(changed)
            planned = {**planned, "average_per": planned.get("average_per") if same else limits.average_per(message)}
        elif not clarification:
            planned = limits.restore(planned, message)
        planned = limits.split_months(planned, message, *(d.isoformat() for d in plan_period(planned, ctx)))
        # Every limit in the words that no part of the plan holds: named, and no figure given.
        declined = limits.unsupported(planned, scope.asked(message), raw.get("constraints") or [])
        if not declined and not clarification and (invented := constraints_mod.unsourced(planned, message, previous if follow_up else None)):
            declined = [limits.Declined("unsourced", invented, "")]
        if isinstance(clarification, scope.Ask):
            declined.insert(0, limits.Declined(clarification.kind, str(clarification), "", yes=clarification.yes))
        elif not clarification and declined:
            clarification = limits.reply(declined, message)
        declined += [d for d in keep if d.kind not in {x.kind for x in declined} or d.kind == "words" and d.what not in {x.what for x in declined}]
        if not clarification and declined:
            clarification = limits.reply(declined, message, again=True)
        if reuse_places and waiting:
            preset = had
    if clarification and not planned.get("clarification"):
        planned = {**planned, "clarification": clarification}
    turn_metrics().set(follow_up=bool(changed), dataset_version=ctx.get("dataset_version"))
    planned = {k: v for k, v in planned.items() if k != "constraints"}  # used here, and not kept: it quotes the question
    return {**_RESET, "plan": planned, "context": ctx, "follow_up": changed,
            "reuse_places": reuse_places, "period_note": period_note,
            "turn_slots": new_slots, "preset_places": preset,
            "declined": [{k: v for k, v in dataclasses.asdict(d).items() if k != "phrase"} for d in declined],
            "quant": req.as_dict() if planned.get("intent") == "forecast" else {}}


async def _filter_turn(state: State) -> dict:
    """The plan of a changed set of filters. Code only: the values are the plan, nothing is read from words."""
    ctx, chosen = await data_context(), filters.State.model_validate(state["filters"])
    if why := filters.problem(chosen, ctx):  # checked by the API already; a stored or other caller is not trusted
        log.error("filters refused in the plan step")
        raise filters.NotPossible(why)
    before = (state.get("last") or {}).get("semantic") or {}
    text = filters.summary(chosen)
    # A limit that got a question back is not in the filters: the answer says so, and so do the next changes to it.
    told, waiting = str(before.get("scope_note") or ""), state.get("open") or {}
    note = limits.filters_note([limits.Declined(**d) for d in waiting.get("limits") or []]) if waiting else told if told.startswith(limits.NOT_IN_FILTERS) else ""
    plan = {**filters.to_plan(chosen, "es" if before.get("language") == "es" else "en"), "clarification": None, "standalone_question": text, "scope_note": note}
    turn_metrics().set(planner="filters", follow_up=False, dataset_version=ctx.get("dataset_version"))
    return {**_RESET, "message": "", "plan": plan, "context": ctx, "follow_up": [], "reuse_places": False, "period_note": None,
            "turn_slots": {}, "preset_places": filters.places(chosen), "quant": {}, "filtered": {"state": chosen.model_dump(mode="json"), "text": text}}


def _updated(ctx: dict, previous: dict, had: list[dict], change: state_updates.Read, message: str) -> dict:
    """The plan of the question before with the updates of this message. What it does not name is the same as before."""
    plan = {**previous, **change.changes, "clarification": None, "scope_note": "", "refers_to_previous_result": True,
            "language": semantic.language(message), "standalone_question": "The question before, with the changes asked for."}
    log.info("follow-up: updates %s", change.changed)
    turn_metrics().set(planner="model", follow_up=True, dataset_version=ctx.get("dataset_version"))
    return {**_RESET, "plan": plan, "context": ctx, "follow_up": change.changed, "reuse_places": "places" not in change.changed and bool(had),
            "period_note": change.note or None, "turn_slots": {}, "preset_places": None, "quant": {}, "let_go": change.let_go}


def _without_limits(ctx: dict, waiting: dict, message: str) -> dict | None:
    """"Yes", "without that": the question that got no figure, now without the limit it named (or
    for the wider area offered). No planner call; the answer says what it covers instead."""
    other = waiting.get("alternative")
    left = [limits.Declined(**d) for d in waiting.get("limits") or []]
    if not limits.accepts(message, left, bool(other)):
        return None
    plan = {k: v for k, v in (waiting.get("plan") or {}).items() if k != "clarification"}
    places = [other["place"]] if other else list(waiting.get("places") or [])
    plan |= {"clarification": None, "buildings": [], "scope_note": other["note"] if other else limits.without_note(left),
             "language": semantic.language(message) if not limits.accepts_only(message) else plan.get("language") or "en",
             "standalone_question": "The question before, for the figures shown here."}
    if other:
        plan["places"] = [other["place"]["mentioned"]]
    turn_metrics().set(planner="deterministic", follow_up=True, dataset_version=ctx.get("dataset_version"))
    return {**_RESET, "plan": plan, "context": ctx, "follow_up": ["limits"], "reuse_places": False,
            "period_note": None, "turn_slots": {}, "preset_places": places, "quant": {}}


def _names(places: list[dict]) -> tuple[str, ...]:
    """The names of a turn's areas, as said and as resolved."""
    return tuple(dict.fromkeys(str(n) for p in places if not p.get("cut")
                               for n in (p.get("mentioned"), (p.get("primary") or {}).get("name")) if n))


def _spans_all(plan: dict, changed: list[str], places: list[dict], message: str) -> bool:
    """"Which precinct had the most?" after a precinct's count: every precinct, not that one."""
    kinds = {(p.get("primary") or {}).get("area_type") for p in places}
    return "dimensions" in changed and bool(kinds & set(plan.get("dimensions") or [])) \
        and len(places) == 1 and not re.search(r"\bthere\b", message, re.IGNORECASE)


# ── ② route ──────────────────────────────────────────────────────────────────────────────


async def route_node(state: State) -> dict:
    plan, ctx = state["plan"], state["context"]
    if plan.get("safety_notice"):
        turn_metrics().set(route="safety")
        return {"route": "safety", "places": [], "unresolved_places": [], "plan": plan}
    if state.get("quant_clarify"):
        return {"route": "clarify", "places": [], "unresolved_places": [], "plan": plan}
    intent = plan["intent"]
    places, unresolved = [], []
    with stage("entity_resolution"):
        if state.get("preset_places") is not None:
            # A forecast slot reply resolved its place already; the rest are the stored ones.
            places = list(state["preset_places"])
        elif state.get("reuse_places"):
            # A follow-up that didn't name a new place keeps the previous turn's resolved
            # entities exactly (no re-resolution that could pick a different match).
            places = list((state.get("last") or {}).get("places") or [])
        else:
            cuts = [] if intent != "data" else list(plan.get("cut_places") or [])
            for name, cut in [(n, False) for n in plan.get("places", [])] + [(n, True) for n in cuts]:
                try:
                    res = await aresolve_place(read_cypher, scope.lookup_name(name))
                except (GraphUnavailable, CypherError):
                    res = {"primary": None}
                if res.get("ambiguous") and not plan.get("clarification"):
                    options = res["ambiguous"]
                    plan = {**plan, "clarification": (
                        "That place name matches several neighborhoods: "
                        + ", ".join(options[:-1]) + f" and {options[-1]}. Which one do you "
                        "mean (or say \"all of them\")?")}
                if res.get("primary"):
                    places.append({"mentioned": name, **({"cut": True} if cut else {}),
                                   **{k: v for k, v in res.items() if k != "ambiguous"}})
                else:
                    unresolved.append(name)
            if intent != "off_topic":
                # Buildings, venues and addresses: geocoded to a point, then placed in its
                # areas. A place name the area lookup couldn't resolve is tried as a building
                # too: the planner doesn't always file "One Trade Center" under buildings.
                tries = list(dict.fromkeys(plan.get("buildings", [])[:2] + unresolved))
                unresolved = [u for u in unresolved if u not in tries]
                for name in tries:
                    hit = await _locate_building(name)
                    if hit:
                        places.append(hit)
                    else:
                        unresolved.append(name)
    if intent == "off_topic" and places:
        # Safety net: the planner sometimes reads an NYC neighborhood as somewhere else
        # ("Jamaica" -> the country). A mentioned place that resolves to an NYC area means it's
        # ours; "Kingston, Jamaica" does not resolve, so genuinely foreign places stay off-topic.
        log.info("off_topic overridden to data: %d mentioned places resolve in NYC",
                 len(places))
        intent = "data"
        plan = semantic.normalize({**plan, "intent": "data"}, state["message"])
        if agree.MODE != "A" and not plan.get("clarification"):
            # plan_node checked nothing of a message it took for off topic: its limits are checked here, and a
            # fragment that does not say what to count ("show me each month it rained") is no question of its own.
            found = limits.unsupported(plan, scope.asked(state["message"]), None)
            if found or not limits.names_subject(state["message"]):
                plan = {**plan, "clarification": limits.reply(found, state["message"]) if found else agree.ASK}
    alternative = None
    spots = [p for p in places if p.get("point")]
    pattern = safety.historical_pattern_request(state.get("message", ""))
    lost = [u for u in unresolved if u in (plan.get("buildings") or []) and limits.PLACE_NAME.match(u) and scope.norm(u) in scope.norm(state.get("message", ""))]
    if intent == "data" and not pattern and not plan.get("clarification") and (spots or lost):
        # A street, an address or a building: the records are not published that finely, so there
        # is no figure for it. The neighborhood is offered as what it is, a wider alternative.
        name = labels.shown(spots[0]) if spots else None
        text, alternative = limits.no_such_place(name, lost[0] if lost and not spots else spots[0]["mentioned"], spots[0] if len(spots) == 1 == len(places) and not unresolved else None,
                                                 scope.spanish(state.get("message", "")))
        plan = {**plan, "clarification": text}
        places = [p for p in places if not p.get("point")]
        state = {**state, "declined": [*(state.get("declined") or []), dataclasses.asdict(limits.Declined("place", text, ""))]}
    if unresolved and intent == "data" and not plan.get("clarification"):
        # Never answer for fewer places than were asked about without saying so.
        plan = {**plan, "clarification": labels.not_found(places, len(set(unresolved)))}
    seen: set = set()  # "the 40th and 75th precincts" can name one area twice
    places = [p for p in places if (k := (p["primary"]["profile_id"], bool(p.get("cut")), bool(p.get("point"))))
              not in seen and not seen.add(k)]
    if intent == "data" and not plan.get("clarification") and not unresolved and not state.get("filtered"):
        had = ((state.get("last") or {}).get("semantic") or {}).get("dimensions") or [] if state.get("follow_up") else []
        plan = semantic.drop_single_values(plan, places, state.get("message", ""), *plan_period(plan, ctx), had=tuple(had))
        plan = semantic.drop_unasked(plan, state.get("message", ""), had=tuple(had))
    updates: dict = {}
    if intent == "forecast":
        plan, updates = _forecast_gate(state, plan, places, unresolved)
    elif state.get("turn_slots"):
        updates = {"turn_slots": {}}
    route = semantic.route(plan, ctx)
    if route == "visit" or (route in ("compiled", "graph") and any(p.get("point") for p in places)
                            and safety.historical_pattern_request(state.get("message", ""))):
        # "When to go to <place>" is never answered as safety advice: a direct question about
        # the recorded hourly pattern gets that pattern (code-written, labelled, averaged per
        # comparable day); anything else gets the fixed limitation and its choices.
        route = "pattern" if safety.historical_pattern_request(state.get("message", "")) \
            and places \
            else "safety"
    turn_metrics().set(route=route)
    if route not in ("none", "clarify", "safety") and not state.get("filtered") and (state.get("period_note") or places):
        # Show how the question was read before the answer arrives.
        emit_public("resolved", {
            "period": (f"{plan['time_start']} to {plan['time_end']}"
                       if plan.get("time_start") and plan.get("time_end") else None),
            "note": state.get("period_note"),
            "places": [_read_as(p) for p in places if not p.get("cut")]})
    return {"route": route, "places": places, "unresolved_places": unresolved, "plan": plan,
            "alternative": alternative, "declined": state.get("declined") or [], **updates}


def _forecast_gate(state: State, plan: dict, places: list[dict],
                   unresolved: list[str]) -> tuple[dict, dict]:
    """Every forecast slot filled and supported, or a fixed question (no model call, no query).
    The request is stored either way, so the next short reply fills only what it names."""
    slots = dict(state.get("turn_slots") or {})
    slots["plan"] = {k: v for k, v in plan.items() if k != "clarification"}
    slots["places"] = places
    if places:
        slots["citywide"] = False
    slots["unknown_places"] = list(unresolved)
    es = slots.get("language") == "es"
    if plan.get("clarification"):  # privacy, an unknown crime type, an ambiguous name
        if resolve.privacy_request(state["message"]):
            return plan, {"turn_slots": {}}  # nothing of a privacy request is kept
        slots |= {"status": "pending", "missing": [], "defaulted": [],
                  "reason": "clarification"}
        return plan, {"turn_slots": slots}
    if unresolved:
        slots["places"] = places + [{"mentioned": u, "primary": {"area_type": "unknown",
                                                                  "name": u}}
                                    for u in unresolved]
    g = forecast_slots.gate(slots, es)
    slots["places"] = places
    if g.ready:
        slots |= {"status": "complete", "missing": [], "defaulted": g.defaulted, "reason": None}
        return plan, {"turn_slots": slots}
    # missing: still needed from the user; defaulted: resolved by a default and disclosed
    slots |= {"status": "pending", "missing": g.missing, "defaulted": g.defaulted,
              "reason": g.reason}
    if g.reason == forecast_slots.UNSUPPORTED_CRIME_TYPE:
        # Remember what was refused; the slot stays open until a supported target is named.
        slots["rejected_types"] = list(dict.fromkeys(
            list(slots.get("rejected_types") or [])
            + forecast_slots.unsupported(plan.get("crime_types") or [])))
        slots["plan"]["crime_types"] = [t for t in plan.get("crime_types") or []
                                        if forecast_slots.target_name(t)]
    if g.reason == forecast_slots.UNSUPPORTED_GEOGRAPHY:
        slots["unknown_places"] = []
    turn_metrics().set(forecast_reason=g.reason, forecast_missing=g.missing)
    log.info("forecast request incomplete: %s missing %s", g.reason, g.missing)
    return {**plan, "clarification": g.reply}, {"turn_slots": slots}


async def _locate_building(name: str) -> dict | None:
    """A building / address -> a resolved place whose primary is its neighborhood (so the
    analysts can filter on it), with the point and its precinct kept for the visit route."""
    try:
        hit = await place_tools.geocode(name)
        if not hit:
            return None
        profile = await place_tools.locate(hit["lat"], hit["lon"])
    except place_tools.PlaceServiceUnavailable:
        return None
    primary = place_tools.neighborhood_match(profile)
    if not primary:
        return None
    pct = profile.get("precinct")
    candidates = [primary] + ([_lookup_match("Precinct", int(pct["id"]), pct["name"], 1.0)]
                              if pct else [])
    return {"mentioned": name, "primary": primary, "candidates": candidates,
            "point": {"label": labels.landmark(string.capwords(hit["label"].split(",")[0])) or primary["name"], "lat": hit["lat"],
                      "lon": hit["lon"]}}


def after_route(state: State) -> str:
    return {"graph": "compiled_analyst", "compiled": "compiled_analyst",
            "forecast": "forecast_analyst", "pattern": "pattern_analyst",
            "knowledge": "knowledge", "safety": "answer", "clarify": "answer",
            "none": "answer"}[state["route"]]


# ── shared retrieval ─────────────────────────────────────────────────────────────────────


async def _retrieve(question: str, examples: int, glossary: int, places: list[dict]) -> dict:
    """Top examples/glossary for the question + profiles of the resolved places."""
    out = {"examples": [], "glossary": [], "profiles": []}
    with stage("retrieval") as st:
        try:
            out = await _retrieve_inner(question, examples, glossary, places)
        except Exception as exc:  # noqa: BLE001 - retrieval is an aid; answer without it
            log.warning("retrieval failed: %s", type(exc).__name__)
            st.fail("degraded")
    return out


async def _retrieve_inner(question: str, examples: int, glossary: int,
                          places: list[dict]) -> dict:
    out = {"examples": [], "glossary": [], "profiles": []}
    vec = await retrieval.embed_question(question)
    if examples:
        out["examples"] = await retrieval.search("ExampleQuery", vec, examples)
    if glossary:
        out["glossary"] = await retrieval.search("GlossaryEntry", vec, glossary)
    out["profiles"] = await retrieval.profiles_by_id(
        [p["primary"]["profile_id"] for p in places])
    return out


def _places_text(places: list[dict], unresolved: list[str]) -> str:
    lines = []
    for p in places:
        prim = p["primary"]
        kind = {"neighborhood": "neighborhood", "precinct": "precinct",
                "council_district": "council district", "borough": "borough"}
        said = p.get("mentioned") or prim["name"]
        line = (f'- "{said}" -> {kind[prim["area_type"]]} '
                f'{prim["name"]!r} (id {prim["id"]}, label {prim["label"]})')
        if p.get("cut"):
            line += ": LEFT OUT of every figure (say so)"
        if p.get("point"):
            line = (f'- "{said}" -> the building/address {p["point"]["label"]!r}, '
                    f'which lies in {kind[prim["area_type"]]} {prim["name"]!r} (id {prim["id"]}, '
                    f'label {prim["label"]}); use that area for counts and say so')
        others = [c for c in p["candidates"] if c["profile_id"] != prim["profile_id"]]
        if others:
            line += "; also matches " + ", ".join(
                f'{kind[c["area_type"]]} {c["name"]!r} (id {c["id"]})' for c in others)
        lines.append(line)
    for u in unresolved:
        lines.append(f'- "{u}" -> NOT FOUND in NYC area names')
    return "\n".join(lines) or "(none)"


# ── bordering areas (fixed graph query, compiled counts) ─────────────────────────────────

GRAPH_DOWN_REPLY = ("The map of which areas border each other isn't available right now, so I can't answer "
                    "that. You can name the areas you want instead.")


async def _bordering(state: State) -> tuple[dict | None, list[dict] | None, str | None]:
    """(the area, the areas that border it, or the reason there is no answer)."""
    plan = state["plan"]
    homes = [p["primary"] for p in state.get("places", []) if not p.get("cut")]
    offer = "I can count reported crime in the areas that border one precinct, neighborhood or council district."
    far = scope.border_problem(state.get("message", ""))
    if far:
        return None, None, f"{far}, so I won't give a figure for that. {offer}"
    if len(homes) != 1 or homes[0]["area_type"] not in neighbors.QUERIES or \
            any(p.get("cut") for p in state.get("places", [])):
        return None, None, f"I can't answer that exactly, so I won't give a figure for it. {offer}"
    kind = homes[0]["area_type"]
    if any(d in semantic.AREA_DIMENSIONS and d != kind for d in plan.get("dimensions") or []):
        return None, None, ("I only know which areas of the same kind border each other (precincts next to a "
                            f"precinct, for example), so I won't give a figure for that. {offer}")
    try:
        with stage("graph_lookup"):
            found = await neighbors.bordering(read_cypher, homes[0])
    except (GraphUnavailable, CypherError):
        return None, None, GRAPH_DOWN_REPLY
    if not found:
        return None, None, f"No area in the data shares a land border with {homes[0]['name']}."
    if plan.get("with_home"):
        found = [homes[0], *found]
    return homes[0], found, None


# ── compiled analyst (deterministic SQL, the default path) ───────────────────────────────


async def compiled_analyst(state: State) -> dict:
    """The semantic plan compiled to parameterised SQL; no LLM writes this query."""
    emit("status", {"step": "querying_sql"})
    plan, ctx, s = state["plan"], state["context"], settings()
    places, home, listed = state.get("places", []), None, None
    if state.get("route") == "graph":
        home, listed, why = await _bordering(state)
        if why:
            return {"outcome": "unavailable", "error": None, "answer": why}
    with stage("query_compilation") as st:
        compiled = compile_plan(plan, [] if home else places, ctx, listed=listed, neighbors_of=home)
        if isinstance(compiled, Unsupported):
            st.fail("declined")
    if isinstance(compiled, Clarify):
        return {"outcome": "clarify", "error": None, "answer": compiled.question,
                "plan": {**plan, "clarification": compiled.question}}
    if isinstance(compiled, Unsupported):
        # A limit no query here can apply: said by code, with no figure, table or model call.
        log.info("compiler declined the plan: %s", compiled.limits)
        return {"outcome": "unavailable", "error": None,
                "answer": compiled.reply_es if scope.spanish(state.get("message", "")) else compiled.reply}
    try:
        check_sql(compiled.sql)  # defence in depth: compiled SQL passes the read-only guard too
    except InvalidQuery as exc:
        log.error("compiled SQL failed the read-only guard: %s", exc)
        return _contract_failure(attempts=1)
    version = ctx.get("dataset_version", "")
    cached = None
    with contextlib.suppress(Exception):
        cached = await answer_cache.get_result(compiled.sql, compiled.params, version)
    turn_metrics().set(result_cache="hit" if cached else "miss")
    try:
        if cached:
            columns, rows, truncated = cached
        else:
            with stage("query_execution"):
                db = s.pg_analytics_db if compiled.db == "analytics" else None
                async with postgres.connection(db) as conn:
                    columns, rows, truncated = await postgres.fetch(conn, compiled.sql,
                                                                    compiled.params)
            columns, rows, stripped = strip_locations(columns, rows)
            if stripped:
                log.warning("compiled result: removed incident locations")
            with contextlib.suppress(Exception):
                await answer_cache.put_result(compiled.sql, compiled.params, version,
                                              columns, rows, truncated)
    except Exception as exc:  # noqa: BLE001 - e.g. statement_timeout
        log.warning("compiled query failed: %s", type(exc).__name__)
        return {"language": "sql", "query": postgres.render(compiled.sql, compiled.params),
                "attempts": 1, "error": "the query failed", "outcome": "query_error"}
    problems = contract.violations(plan, columns, compiled.semantics, compiled.description)
    if state.get("agreed") and agree.MODE == "C":
        problems = [*problems, *agree.query_problems(state["agreed"], plan, places, compiled.sql, compiled.params)]
    if state.get("filtered"):
        problems = [*problems, *filters.uncovered(filters.State.model_validate(state["filtered"]["state"]), compiled.description, compiled.params)]
    if problems:
        # The rows answer a different question than the plan asked: never write an answer
        # from them (plan fields and column names only in the log, never the question).
        log.error("compiled result does not have the shape the plan asks for: %s", problems)
        return _contract_failure(attempts=1)
    got = {} if state.get("filtered") else await _retrieve(plan["standalone_question"], examples=0, glossary=2, places=state.get("places", []))
    caveats = list(compiled.description.get("notes") or []) + _dataset_caveats(plan, ctx)
    return {**got, "language": "sql", "query": postgres.render(compiled.sql, compiled.params),
            "params": compiled.params, "description": compiled.description, "sql": compiled.sql,
            "semantics": compiled.semantics.as_dict(), "columns": columns, "rows": rows,
            "truncated": truncated, "attempts": 1, "outcome": "answered", "caveats": caveats}


CONTRACT_FAILURE = "the result did not match the question"
QUERY_FAILED_REPLY = (
    "I couldn't get figures for that question: the lookup didn't work, so I can't say whether there "
    "are any records. Please try asking it in a different way.")
CONTRACT_FAILURE_REPLY = (
    "I couldn't produce a result with the breakdown and figures this question asks for, so I "
    "won't answer it from a partial result. Try asking for fewer things at once (for example "
    "one period, or one measure).")


def _contract_failure(attempts: int) -> dict:
    """A controlled error: the rows (if any) are dropped and no answer is written from them."""
    return {"language": "sql", "query": None, "columns": [], "rows": [], "truncated": False,
            "attempts": attempts, "error": CONTRACT_FAILURE, "outcome": "query_error",
            "contract_violation": True}


def _dataset_caveats(plan: dict, ctx: dict) -> list[str]:
    out = []
    if plan.get("metric") == "rate_per_100k":
        out.append("Rates divide reported complaints by 2020 Census residents, not visitors or "
                   "workers; areas with under 1,000 residents and non-residential areas (parks, "
                   "cemeteries, airports, Rikers Island) are left out of rate rankings. A rate "
                   "is not a measure of personal risk.")
    if plan.get("metric") == "rate_per_100k" and semantic.compares_periods(plan):
        out.append("Both periods' rates use the same 2020 Census population. A percent change "
                   "is left empty (not zero) when the earlier rate is zero or a period has no "
                   "data.")
    if plan.get("dataset") == "shootings" and plan.get("shooting_measure") == "victims":
        out.append("Victim counts for shootings are published through 2024; later rows have no "
                   "victim figure (not zero).")
    if plan.get("metric") == "arrests_per_100_complaints":
        out.append("Arrests per 100 complaints compares two separate counts; it is not the share "
                   "of complaints solved.")
    if str(ctx.get("data_through", ""))[:4] in (plan.get("time_end") or "")[:4]:
        out.append(f"{ctx['data_through_year']} is year-to-date (data through "
                   f"{ctx['data_through']}).")
    return out


# ── forecast analyst (code only) ─────────────────────────────────────────────────────────


MAX_FORECAST_AREAS = 6
FORECAST_SEMANTICS = ResultSemantics({
    "area": ColumnSemantics("area", "dimension"),
    "date": ColumnSemantics("date", "dimension"),
    "crime_type": ColumnSemantics("crime_type", "dimension"),
    # Expected counts: summing them over days gives the expected total for those days.
    "predicted_crimes": ColumnSemantics("predicted_crimes", "additive"),
    "predicted": ColumnSemantics("predicted", "additive"),
    # Interval bounds are quantiles: never added up or averaged.
    "low": ColumnSemantics("low", "non_additive"),
    "high": ColumnSemantics("high", "non_additive"),
})


def _forecast_window(plan: dict, today: dt.date) -> tuple[dt.date, dt.date]:
    try:
        start = dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start") else None
        end = dt.date.fromisoformat(plan["time_end"]) if plan.get("time_end") else None
    except ValueError:
        start = end = None
    default = forecast_slots.default_window(today)
    start = start or default.start
    return start, end or start + dt.timedelta(days=forecast_slots.DEFAULT_DAYS - 1)


def _unavailable(reason: str, text: str, query: str | None = None) -> dict:
    """A forecast that can't be shown: fixed text, no answer model, never cached."""
    turn_metrics().set(forecast_reason=reason)
    log.info("forecast unavailable: %s", reason)
    return {"language": "forecast", "query": query, "columns": [], "rows": [], "attempts": 1,
            "outcome": "unavailable", "answer": text, "error": None,
            "caveats": [], "description": {"dataset": "forecast", "reason": reason}}


async def forecast_analyst(state: State) -> dict:
    """Forecasts for every requested area (or citywide), each row labelled with its area.

    Availability is classified before anything is written: a window with no forecast rows is
    "not generated", "outside the horizon" or "stale", in fixed text, never zero."""
    emit("status", {"step": "forecasting"})
    plan = state["plan"]
    slots = state.get("turn_slots") or {}
    es = slots.get("language") == "es"
    today = today_ny()
    start, end = _forecast_window(plan, today)
    asked = (start, end)
    areas = [p["primary"] for p in state.get("places", []) if p.get("primary")]
    if len(areas) > MAX_FORECAST_AREAS:
        q = f"I can compare forecasts for at most {MAX_FORECAST_AREAS} areas at once; which ones?"
        return {"outcome": "clarify", "answer": q, "plan": {**plan, "clarification": q}}
    types = list(plan.get("crime_types") or [])
    by_type = bool(types)
    with stage("query_execution"):
        covs = await (forecast.type_coverage() if by_type else forecast.total_coverage())
    targets = areas or [None]
    target_label = ", ".join(types) if types else ("todas las denuncias" if es
                                                    else "all reported complaints")
    # availability per area type (boroughs and the city read neighborhood rows)
    plans: dict[str, forecast_slots.Availability] = {}
    for atype in {forecast.coverage_area_type(a) for a in targets}:
        plans[atype] = forecast_slots.classify(start, end, today, covs.get(atype),
                                               [forecast_slots.target_name(t) or t
                                                for t in types])
    first_type = forecast.coverage_area_type(targets[0])
    cov = covs.get(first_type)
    turn_metrics().set(forecast_horizon_days=(end - today).days,
                       forecast_days_ahead=(cov.last - today).days if cov and cov.last
                       else None)
    usable = [a for a in targets if plans[forecast.coverage_area_type(a)].reason is None]
    if not usable:
        av = plans[first_type]
        where = ", ".join(a["name"] for a in areas) or ("Nueva York" if es else "New York City")
        return _unavailable(av.reason, forecast_slots.unavailable_reply(
            av, asked, cov, target_label, where, es))
    av = plans[forecast.coverage_area_type(usable[0])]
    cov = covs[forecast.coverage_area_type(usable[0])]
    start, end = av.start, av.end
    query_types = [t for t in types if t not in av.missing_targets]
    columns: list[str] = []
    rows: list[dict] = []
    exact: list[dict] = []
    truncated = False
    with stage("query_execution"):
        for area in usable:
            label = area["name"] if area else "New York City"
            if by_type:
                cols, part, trunc = await forecast.crime_type_forecast(
                    area, query_types, start, end)
            else:
                cols, part, trunc = await forecast.total_forecast(area, start, end)
            # Full-precision values stay in state for arithmetic and lineage, out of the table.
            cols, part, part_exact = forecast.split_exact(cols, part)
            columns = ["area", *cols]
            rows += [{"area": label, **r} for r in part]
            exact += part_exact
            truncated = truncated or trunc
    names = [a["name"] for a in areas] or ["citywide"]
    if not rows:
        # Covered dates, yet no rows for these areas: missing, not a forecast of zero.
        where = ", ".join(a["name"] for a in areas) or ("Nueva York" if es else "New York City")
        return _unavailable(forecast_slots.NO_MATCH, forecast_slots.unavailable_reply(
            forecast_slots.Availability(forecast_slots.NO_MATCH), asked, cov, target_label,
            where, es))
    source = ("studio_area_snapshot (per crime type, daily, 10th-90th percentile range)"
              if by_type else "predictions (all reported complaints, daily, no range)")
    generated = cov.generated if cov else None
    query = (f"forecast source={source}; areas={names}; "
             f"crime_types={query_types or 'all'}; dates={start}..{end}; "
             f"forecasts available {cov.first}..{cov.last}"
             + (f"; model trained on data through {generated}" if generated else ""))
    caveats = [("These are model forecasts of reported complaints (expected daily counts), "
                "not observed crimes and not a measure of anyone's personal risk.")]
    if av.partial:
        caveats.append(f"Forecasts are only available from {cov.first} to {cov.last}; the "
                       f"period was limited to {start} to {end} (asked: {asked[0]} to "
                       f"{asked[1]}).")
        emit_public("resolved", {"period": f"{start} to {end}", "note": caveats[-1], "places": []})
    if av.missing_targets:
        caveats.append("No forecasts are generated for: " + ", ".join(av.missing_targets) + ".")
    if by_type and any(a is None or a["area_type"] == "borough" for a in usable):
        caveats.append("Borough and citywide figures add up neighborhood forecasts, so they "
                       "have no likely range.")
    source = forecast_slots.period_source(slots) if slots else forecast_slots.PERIOD_DEFAULT
    if source == forecast_slots.PERIOD_DEFAULT:
        caveats.append(f"No period was named, so this uses the next 7 days ({asked[0]} to "
                       f"{asked[1]}); name other dates to change it.")
    if slots.get("asks_method"):
        caveats.append(forecast_slots.METHOD_NOTE
                       + (f" The newest per-crime-type batch was trained on data through "
                          f"{generated}." if generated else ""))
    skipped = [a["name"] for a in areas if a not in usable]
    missing = [a["name"] for a in areas if a in usable
               and not any(r["area"] == a["name"] for r in rows)]
    if skipped or missing:
        caveats.append("No forecast rows for: " + ", ".join(skipped + missing)
                       + " (this is not a forecast of zero).")
    turn_metrics().set(forecast_reason="available" if not av.partial else "partial")
    req = quant.Request.from_dict(state.get("quant"))
    qparts = await _quant_parts(req, columns, rows, exact, usable, by_type, query_types,
                                truncated=truncated, partial=av.partial or bool(skipped or missing
                                                                                 or av.missing_targets),
                                asked=asked, shown=(start, end), period_source=source,
                                today=today)
    got = await _retrieve(plan["standalone_question"], examples=0, glossary=1,
                          places=state.get("places", []))
    return {**got, **qparts, "language": "forecast", "query": query, "columns": columns,
            "rows": rows, "forecast_exact": exact,
            "truncated": truncated, "attempts": 1, "outcome": "answered", "error": None,
            "semantics": FORECAST_SEMANTICS.as_dict(), "caveats": caveats,
            "description": {"dataset": "forecast", "areas": names,
                            "period": f"{start} to {end}",
                            "requested_period": f"{asked[0]} to {asked[1]}",
                            "period_source": source,
                            "grain": "daily",
                            "bounds": ("low/high: 10th-90th percentile range" if by_type
                                       else "none for daily totals"),
                            "model_data_through": str(generated) if generated else None,
                            "crime_types": query_types or ["all"]}}


def _partial_note(rows: list[dict], truncated: bool, partial: bool, asked: tuple,
                  shown: tuple) -> str | None:
    """Said before any derived figure when the rows it is computed from are not the whole
    request."""
    if truncated:
        return (f"Note: the forecast result was capped at {len(rows)} rows, so the figures "
                "below cover only the rows returned, not the whole request.")
    if partial:
        days = (asked[1] - asked[0]).days + 1
        got = len({r.get("date") for r in rows})
        return (f"Note: forecasts cover only {got} of the {days} requested days ({shown[0]} to "
                f"{shown[1]}; asked: {asked[0]} to {asked[1]}), so the figures below cover "
                "only those days.")
    return None


async def _quant_parts(req: quant.Request, columns: list[str], rows: list[dict],
                       exact: list[dict], usable: list, by_type: bool, types: list[str], *,
                       truncated: bool, partial: bool, asked: tuple, shown: tuple,
                       period_source: str, today: dt.date) -> dict:
    """The typed quantitative parts of a forecast answer: arithmetic over the point
    forecasts (checked by quant.verify), ledger lineage and the closest stored evaluation.
    A part that cannot be answered is typed as such; it never fails the forecast."""
    out: dict = {"derived": [], "lineage": [], "evaluation": [], "partial_note": None}
    if not req.any:
        return out
    if req.aggregations:
        try:
            derived = quant.compute(columns, rows, exact, req.aggregations)
        except quant.AggregationError as e:
            log.warning("forecast aggregation refused: %s", type(e).__name__)
            derived = []
        bad = [p for d in derived for p in quant.verify(d, rows)]
        if bad:
            log.warning("forecast aggregation failed its own check (%d problems)", len(bad))
            derived = []
        out["derived"] = derived
        out["partial_note"] = _partial_note(rows, truncated, partial, asked, shown)
    one_area = len(usable) == 1 and usable[0] is not None and \
        usable[0]["area_type"] != "borough"
    kind = "per_area" if by_type and one_area else "summed"
    for t in (types or [None]) if (req.lineage or req.evaluation) else []:
        idx = [i for i, r in enumerate(rows) if t is None or r.get("crime_type") == t]
        sub_rows, sub_exact = [rows[i] for i in idx], [exact[i] for i in idx]
        ledger = None
        if kind == "per_area" and t:
            dates = [dt.date.fromisoformat(str(r["date"])[:10]) for r in sub_rows]
            cutoffs = sorted({dt.date.fromisoformat(e["cutoff"]) for e in sub_exact
                              if e.get("cutoff")})
            try:
                with stage("query_execution"):
                    ledger = await forecast.lineage(usable[0], t, dates, cutoffs)
            except Exception as exc:  # noqa: BLE001 - a part, typed as unavailable
                log.warning("forecast lineage read failed: %s", type(exc).__name__)
                ledger = None
        lin = quant.lineage_summary(sub_rows, sub_exact, ledger, period_source,
                                    kind if t else "summed")
        lin["crime_type"] = t
        if req.lineage:
            out["lineage"].append(lin)
        if req.evaluation:
            if kind != "per_area" or not t:
                ev = {"status": "unavailable", "reason": "no_matching_slice"}
            else:
                horizons = lin.get("horizon_days") or sorted({
                    (dt.date.fromisoformat(str(r["date"])[:10])
                     - dt.date.fromisoformat(e["cutoff"])).days
                    for r, e in zip(sub_rows, sub_exact, strict=True) if e.get("cutoff")})
                bucket = quant.horizon_bucket(horizons)
                try:
                    with stage("query_execution"):
                        stored = await forecast.evaluations(usable[0], t, bucket)
                except Exception as exc:  # noqa: BLE001 - a part, typed as unavailable
                    log.warning("forecast evaluation read failed: %s", type(exc).__name__)
                    stored = None
                ev = quant.pick_evaluation(
                    stored, forecast.studio_crime_type(t), str(usable[0]["id"]),
                    usable[0]["name"], usable[0]["area_type"], bucket,
                    lin.get("model_run_id") or [])
            ev["crime_type"] = t
            out["evaluation"].append(ev)
    return out


async def forecast_status() -> dict:
    """Forecast freshness for the readiness report (never gates readiness)."""
    today = today_ny()
    out: dict = {"status": "unknown"}
    try:
        async with asyncio.timeout(3):
            total = (await forecast.total_coverage()).get("neighborhood")
            typed = (await forecast.type_coverage()).get("neighborhood")
    except Exception:  # noqa: BLE001 - reported, not raised (a timeout too)
        return out
    lasts = [c.last for c in (total, typed) if c and c.last]
    if not lasts:
        return {"status": "unavailable"}
    through = min(lasts)
    out = {"status": "fresh" if through >= today + dt.timedelta(days=1) else "stale",
           "through": through.isoformat(), "days_ahead": (through - today).days}
    if typed and typed.generated:
        out["model_data_through"] = typed.generated.isoformat()
    return out


# ── pattern: the recorded hourly pattern of an area (safety.py) ───────────────────────────


async def place_for_pattern(name: str) -> dict | None:
    """A typed place -> a resolved place (an area, or a building with the area containing it),
    the same order as route_node: areas first, then buildings and addresses."""
    try:
        res = await aresolve_place(read_cypher, name)
    except (GraphUnavailable, CypherError):
        res = {"primary": None}
    if res.get("primary") and not res.get("ambiguous"):
        return {"mentioned": name, **{k: v for k, v in res.items() if k != "ambiguous"}}
    return await _locate_building(name)


async def hourly_pattern(place: dict, weekday: int | None, ctx: dict, lang: str = "en") -> dict:
    """The hourly pattern of reported complaints in the area containing `place` (safety.py:
    averages per comparable day, the dates, the day count, the geography)."""
    area = place["primary"]
    data_through = dt.date.fromisoformat(str(ctx["data_through"]))
    start, end = place_tools.window(data_through)
    counts, midnight, query = await place_tools.hourly_counts(area, weekday, start, end)
    n_days = safety.comparable_days(start, end, weekday)
    columns, rows = safety.pattern_rows(counts, n_days, weekday)
    point = place.get("point")
    return {"columns": columns, "rows": rows, "query": query, "pattern": {
        "area_name": area["name"], "area_kind": area["area_type"].replace("_", " "),
        "landmark": point["label"] if point else None, "weekday": weekday,
        "start": start.isoformat(), "end": (end - dt.timedelta(days=1)).isoformat(),
        "n_days": n_days, "years": place_tools.YEARS, "data_through": data_through.isoformat(),
        "midnight": midnight, "lang": lang, "rows": rows}}


def _place_of(state: State) -> str | None:
    """The place of a visit question, by its official name; a planner's own words are not kept."""
    return next((n for p in state.get("places") or [] if (n := labels.shown(p))), None)


def resolved_event(place: dict) -> dict:
    """How the place was read: the area the counts are for."""
    return {"period": None, "note": None, "places": [_read_as(place)]}


def _read_as(place: dict) -> dict:
    """One place of a "resolved" event. The everyday name is ours, from the alias list; the words
    the planner or the visitor used are not repeated."""
    name = place["primary"]["name"]
    return {"mentioned": labels.known(place.get("mentioned")) or name, "name": name,
            "type": place["primary"]["area_type"]}


async def pattern_analyst(state: State) -> dict:
    """A direct historical question about the hourly pattern near a place: code-written, for
    the area that contains it, as averages per comparable day. No model call."""
    emit("status", {"step": "locating"})
    ctx, message = state["context"], state.get("message", "")
    found = state.get("places", [])
    place = next((p for p in found if p.get("point")), None) or (found[0] if found else None)
    if not place:
        return {"outcome": "no_valid_query", "attempts": 0,
                "error": "could not find that place in New York City; try a street address, "
                         "a building name or a neighborhood"}
    reading = safety.read_day(message, resolve.today_nyc())
    if reading.conflict:
        return {"outcome": "clarify", "attempts": 0,
                "answer": safety.date_question(reading.conflict, safety.language(message))}
    try:
        out = await hourly_pattern(place, reading.weekday, ctx, safety.language(message))
    except Exception as exc:  # noqa: BLE001 - a failed lookup is a failed answer, not a crash
        log.warning("hourly pattern query failed: %s", type(exc).__name__)
        return {"outcome": "query_error", "attempts": 1, "error": "the lookup failed"}
    return {**out, "language": "sql", "truncated": False, "attempts": 1, "outcome": "answered",
            "error": None}


# ── knowledge (definitions) ──────────────────────────────────────────────────────────────


async def knowledge(state: State) -> dict:
    emit("status", {"step": "searching_knowledge"})
    got = await _retrieve(state["plan"]["standalone_question"], examples=0, glossary=3,
                          places=state.get("places", []))
    return {**got, "outcome": "answered"}


# ── result summary (exact arithmetic in code, never by the LLM) ──────────────────────────


def summarize(columns: list[str], rows: list[dict], semantics: ResultSemantics | None = None,
              truncated: bool = False) -> dict:
    """Exact, metric-aware figures over the returned rows (metrics.summarize)."""
    return metric_summary(columns, rows, semantics, truncated)


# ── evidence ─────────────────────────────────────────────────────────────────────────────

_KIND = {"neighborhood": "neighborhood", "precinct": "precinct",
         "council_district": "council district", "borough": "borough"}


def comparison_periods(plan: dict, ctx: dict) -> dict:
    """The two windows a comparison plan sets side by side, from the same normalized-plan logic
    the compiler uses (never from the question text). A window the data does not cover is
    labelled so; one that cannot be determined is None."""
    try:
        earlier, later = comparison_windows(plan, *plan_period(plan, ctx), ctx)
    except (KeyError, TypeError, ValueError):
        return {"earlier": None, "later": None}

    def label(w) -> str:
        return w.label if w.known else f"{w.label} (no data)"

    return {"earlier": label(earlier), "later": label(later),
            "span": f"{earlier.start.isoformat()} to {later.end.isoformat()}"}


def build_evidence(state: State) -> Evidence:
    plan, ctx = state["plan"], state["context"]
    columns, rows = state.get("columns", []), state.get("rows", [])
    declared = ResultSemantics.from_dict(state["semantics"]) if state.get("semantics") else None
    sem = semantics_for(columns, rows, declared)
    desc = state.get("description") or {}
    derived = list(state.get("derived") or [])
    summary = metric_summary(columns, rows, sem, bool(state.get("truncated")))
    if derived:
        # The checked full-precision results replace the summary's total and average of the
        # rounded point column: one total, computed once, from the unrounded values.
        for d in {d["source_field"] for d in derived}:
            if isinstance(summary.get(d), dict):
                summary[d] = {k: v for k, v in summary[d].items()
                              if k not in ("total", "average", "average_over")}
    average = {}
    if desc.get("average") and len(columns) == 2 and not state.get("truncated"):
        # The mean over the whole months or years asked for; one without a row had none.
        col, a = next(c for c in columns if c != desc["average"]["per"]), desc["average"]
        average = {**a, "value": round(sum(r[col] or 0 for r in rows) / a["over"], 2)}
        summary[col] = {**summary.get(col, {}), "average": average["value"],
                        "average_over": f"{a['over']} {a['per']}s"}
    entities = []
    if desc.get("area_keys") is not None and not any(p.get("point") for p in state.get("places", [])):
        # The areas the query covered, by the compiler's own record, never the plan's list.
        entities = [a for a in desc["areas"] if a != "citywide"] or [scope.WHOLE_CITY]
        if desc.get("neighbors_of") and state.get("places"):
            entities = [f"the areas bordering {state['places'][0]['primary']['name']}: " + "; ".join(entities)]
    for p in state.get("places", []) if not entities else []:
        prim = p["primary"]
        name = f"{_KIND[prim['area_type']]} {prim['name']}"
        entities.append(f"{p['point']['label']} (in {name})" if p.get("point") else name)
    if plan.get("time_start") or plan.get("time_end"):
        period = f"{plan.get('time_start') or '2006-01-01'} to {plan.get('time_end') or ctx['data_through']}"
    else:
        period = None
    period = desc.get("period") or period
    if state.get("route") in ("none", "knowledge", "clarify") and not period:
        period = f"2006-01-01 to {ctx['data_through']}"
    comparison = {}
    if state.get("language") == "sql" and plan.get("intent") == "data" \
            and plan.get("dataset") not in ("subway", "compstat") and semantic.compares_periods(plan):
        comparison = comparison_periods(plan, ctx)
        # The evidence covers both windows (each figure is still bound to its own one).
        period = comparison.pop("span", None) or period
    notes = ([state["period_note"]] if state.get("period_note") else []) + \
        list(state.get("caveats") or [])
    notes += [g["text"] for g in state.get("glossary", [])]
    notes += [p["text"] for p in state.get("profiles", [])]
    return Evidence(
        question=plan.get("standalone_question", state.get("message", "")),
        intent=plan.get("intent", ""),
        dataset=desc.get("dataset") or plan.get("dataset"),
        data_version=f"{ctx.get('dataset_version')}; data through {ctx['data_through']}",
        entities=entities, period=period, query_language=state.get("language"),
        period_source=desc.get("period_source"),
        query=state.get("query"),
        params={k: (v.isoformat() if isinstance(v, dt.date) else v)
                for k, v in (state.get("params") or {}).items()},
        columns=columns, rows=rows, row_count=len(rows),
        truncated=bool(state.get("truncated")), semantics=sem.as_dict(),
        summary=summary,
        caveats=notes, crime_types=[t for t in desc["crime_types"] if t != "all"] if desc.get("crime_types")
        else list(plan.get("crime_types") or []),
        derived=derived,
        extra={},
        scope=scope.Covered.of(desc).as_dict() if desc.get("area_keys") is not None else {},
        limits={k: v for k, v in (desc.get("filters") or {}).items() if k in scope.LIMIT_KEYS}
        if desc.get("area_keys") is not None else {},
        comparison=comparison, average=average,
        share_part=[k for k in plan.get("share_part") or [] if k != "both"],
    )


# ── ③ answer (validated, then streamed) ──────────────────────────────────────────────────


def _answer_input(state: State, ev: Evidence | None = None) -> str:
    plan, ctx, s = state["plan"], state["context"], settings()
    ev = ev or build_evidence(state)
    parts = [f"Question: {plan['standalone_question']}",
             (f"Intent: {plan['intent']}; data through {ctx['data_through']}; complaint, arrest "
              "and shooting records start in 2006.")]
    if state.get("places") or state.get("unresolved_places"):
        parts.append("Places:\n" + _places_text(state.get("places", []),
                                                state.get("unresolved_places", [])))
    if state.get("outcome") == "answered" and state.get("language"):
        parts.append("EVIDENCE PACKET (the only source you may use):\n" + ev.for_prompt(s.llm_rows))
        if quant.Request.from_dict(state.get("quant")).any:
            parts.append(prompts.QUANT_INSTRUCTIONS)
    elif state.get("outcome") in ("no_valid_query", "query_error"):
        parts.append(f"No valid result: {state.get('error')}. Apologise briefly and suggest a "
                     "rephrasing; do not guess numbers.")
    elif ev.caveats:
        parts.append("Relevant notes:\n" + "\n".join(f"- {c}" for c in ev.caveats))
    if plan["intent"] == "off_topic":
        parts.append("This is outside what the assistant can answer: explain in one or two "
                     "sentences that it answers questions about reported crime in New York "
                     "City (2006 to the latest data) and crime forecasts. No chart.")
    if plan["intent"] == "greeting":
        parts.append("Reply briefly and say what kinds of questions you can answer. No chart.")
    return "\n\n".join(parts)


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)


def parse_contract(raw: str) -> tuple[str, dict, list[str]]:
    """Split a model reply into (answer text, meta, contract problems).

    The contract is: Markdown answer, then META_MARKER and one JSON object with "claims" (a
    list) and "chart" (an object or null). Reasoning blocks are removed and never shown.
    """
    raw = _THINK.sub("", raw)
    marker = prompts.META_MARKER
    cut = raw.find(marker)
    text = re.sub(r"\n\s*(-{3,}|\*{3,}|_{3,})\s*$", "", (raw[:cut] if cut >= 0 else raw).strip())
    if cut < 0:
        return text, {}, ["the reply is missing its claims block"]
    tail = raw[cut + len(marker):].strip()
    meta = None
    for candidate in (tail, tail.splitlines()[0] if tail else ""):
        try:
            meta = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(meta, dict):
        return text, {}, ["the claims block is not a JSON object"]
    problems = []
    if not isinstance(meta.get("claims", []), list):
        problems.append("claims must be a list")
        meta["claims"] = []
    if meta.get("chart") is not None and not isinstance(meta.get("chart"), dict):
        meta["chart"] = None
    return text, {"claims": meta.get("claims", []), "chart": meta.get("chart")}, problems


async def _write(system: str, user: str) -> tuple[str, dict, list[str]]:
    """Generate the whole answer (it is validated before anyone sees it)."""
    buf = ""
    async for token in llm.stream_text(llm.chat_model("low", temperature=0.2),
                                       [SystemMessage(system), HumanMessage(user)]):
        buf += token
    turn_metrics().llm_calls += 1
    if _diagnostics_on():
        diagnostics.contract_stage_var.set(diagnostics.contract_stage(buf))
    return parse_contract(buf)


def _diagnostics_on() -> bool:
    return bool(getattr(settings(), "answer_diagnostics", False))


def _log_fingerprint(attempt: int, text: str, ev: Evidence, claims) -> None:
    """Structure only (rule IDs, column names, number kinds): never text or values."""
    if not _diagnostics_on():
        return
    try:
        fp = diagnostics.fingerprint(text, ev, claims, diagnostics.contract_stage_var.get())
    except Exception:  # noqa: BLE001 - diagnostics must never change the answer
        log.warning("answer validation fingerprint (attempt %d) unavailable", attempt)
        return
    log.warning("answer validation fingerprint (attempt %d): %s", attempt,
                diagnostics.compact(fp))


def _emit_text(text: str, size: int = 48) -> None:
    """Stream a validated answer to the page in small pieces."""
    for i in range(0, len(text), size):
        emit("token", text[i:i + size])


def _internal(text: str) -> list[str]:
    """Internal data in a written answer is a reason to reject it, like a wrong figure."""
    return ["internal data in the answer: write only the answer for the reader before the marker"] \
        if response.leak(text) else []


def _figures_only(state: State, ev: Evidence) -> str:
    """What is said when the written answer can't be used. "No records matched" is said only of a
    query that ran and returned none."""
    if state.get("outcome") in ("no_valid_query", "query_error"):
        return response.QUERY_FAILED_REPLY
    return data_only_answer(ev)


async def validated_answer(state: State, ev: Evidence) -> tuple[str, dict, dict]:
    """(text, chart meta, validation record). Regenerates once; then a data-only answer."""
    ctx, plan = state["context"], state["plan"]
    system = prompts.ANSWER_SYSTEM.format(data_through=ctx["data_through"],
                                          data_year=str(ctx["data_through"])[:4],
                                          wants_chart=plan.get("wants_chart", "auto"))
    user = _answer_input(state, ev)
    with stage("answer_generation"):
        text, meta, contract = await _write(system, user)
    with stage("validation") as st:
        problems, checked = validate_answer(text, ev, meta.get("claims"))
        problems = contract + _internal(text) + problems
        if problems:
            st.fail("rejected")
    if not problems:
        return text, meta, {"status": "passed", "problems": [], "claims": len(checked)}
    log.warning("answer rejected by the validator: %s", problem_kinds(problems))
    _log_fingerprint(1, text, ev, meta.get("claims"))
    retry = (user + "\n\nYour previous answer was REJECTED because:\n"
             + "\n".join(f"- {p}" for p in problems[:12])
             + "\nRewrite it using only the evidence packet, with a claim for every figure, "
               "without those problems.")
    with stage("answer_generation"):
        text2, meta2, contract2 = await _write(system, retry)
    with stage("validation") as st:
        problems2, checked2 = validate_answer(text2, ev, meta2.get("claims"))
        problems2 = contract2 + _internal(text2) + problems2
        if problems2:
            st.fail("rejected")
    if not problems2:
        return text2, meta2, {"status": "regenerated", "problems": problems,
                              "claims": len(checked2)}
    log.warning("regenerated answer rejected too: %s; returning the data-only answer",
                problem_kinds(problems2))
    _log_fingerprint(2, text2, ev, meta2.get("claims"))
    return _figures_only(state, ev), meta, {"status": "data_only", "problems": problems + problems2,
                                        "claims": 0}


def _code_built_forecast(state: State, ev: Evidence) -> tuple[str, dict, dict] | None:
    """An answered forecast, written by code from the typed rows (forecast_answer.py) and
    checked by the same claim validator as a written answer; None when it is not a forecast or
    the text failed its own check (then the rows are listed as they are)."""
    if state.get("route") != "forecast" or state.get("outcome") != "answered" or \
            not state.get("rows"):
        return None
    es = (state.get("turn_slots") or {}).get("language") == "es"
    caveats = list(state.get("caveats") or [])
    # The first caveat (what forecasts are) and the default-period note are said by the text.
    notes = [c for c in caveats[1:] if not c.startswith("No period was named")]
    built = forecast_answer.compose(ev, list(state.get("forecast_exact") or []), notes, es)
    if built is None:
        return None
    with stage("validation") as st:
        problems, checked = validate_answer(built.text, built.evidence, built.claims)
        if problems:
            st.fail("rejected")
    if problems:
        log.warning("code-built forecast answer failed its own check: %s; listing the rows",
                    problem_kinds(problems))
        return None
    return built.text, {"chart": built.chart}, {"status": "code_built", "problems": [],
                                                 "claims": len(checked)}


NO_FIGURE_INTENTS = ("greeting", "off_topic", "definition")


def _code_built_data(state: State, ev: Evidence) -> tuple[str, dict, dict] | None:
    """The answer to any question about figures, from code (factual.py): no model writes a sentence
    that holds a figure, so none can relabel, reverse or widen one. None only for the replies that
    hold no figures (a greeting, an off-topic question, a definition)."""
    plan = state["plan"]
    if plan.get("intent") in NO_FIGURE_INTENTS and not state.get("query"):
        return None
    es = scope.spanish(state.get("message", "")) or plan.get("language") == "es"
    notes = ([state["period_note"]] if state.get("period_note") else []) + list(state.get("caveats") or [])
    built, problems = None, []
    if state.get("route") != "forecast":
        with stage("validation") as st:
            try:
                built = factual.compose(ev, state.get("description") or {}, notes, state.get("message", ""), es)
                problems = factual.check(built, ev) if built else []
            except Exception as exc:  # noqa: BLE001 - an unexpected result shape lists its rows
                built, problems = None, [f"the answer could not be put into words ({type(exc).__name__})"]
            if problems:
                st.fail("rejected")
    if built and not problems:
        return built.text, {"chart": built.chart}, {"status": "composed", "problems": [], "claims": len(built.claims)}
    if problems:
        log.warning("code-built answer failed its own check: %s; listing the rows", problem_kinds(problems))
    return data_only_answer(ev), {}, {"status": "data_only", "problems": problems, "claims": 0}


def _last(state: State, plan: dict, rows: list[dict], columns: list[str]) -> dict:
    """What a follow-up may build on: the structured plan, resolved entities and query."""
    places = [{k: p[k] for k in ("mentioned", "primary", "candidates", "point", "cut") if k in p}
              for p in state.get("places", [])]
    return {
        "semantic": {k: v for k, v in plan.items() if k != "clarification"},
        "places": places, "language": state.get("language") or "",
        "query": state.get("query") or "",
        "params": {k: (v.isoformat() if isinstance(v, dt.date) else v)
                   for k, v in (state.get("params") or {}).items()},
        "dataset_version": state["context"].get("dataset_version"),
        "result_ref": answer_cache.result_ref(columns, rows), "columns": columns,
        # What the answer covers: a stored answer is replayed only for a question it covers.
        **({"covers": scope.Covered.of(state["description"]).as_dict()}
           if (state.get("description") or {}).get("area_keys") is not None else {}),
        "top": _top(state, plan, columns, rows), "shown": _shown(plan, columns, rows), "filters": _filters_of(state, plan),
        **({"period_source": forecast_slots.period_source(state["turn_slots"])}
           if plan.get("intent") == "forecast" and state.get("turn_slots") else {}),
    }


def _filters_of(state: State, plan: dict) -> dict | None:
    """The filters that are exactly the query of this answer, or None."""
    if state.get("route") != "compiled" or not state.get("sql"):
        return None
    got = filters.of_turn(plan, state.get("places") or [], state["context"], state["sql"], state.get("params") or {})
    return got.model_dump(mode="json") if got else None


def _offered(state: State, plan: dict, outcome: str) -> dict | None:
    """The filters shown with this turn. Beside an answer: its own. Beside a question back: those of
    the last answer, or of all reported crime, never a guess at what the message meant."""
    if outcome == "answered":
        own = _filters_of(state, plan)
        return {"basis": "answer", "state": own} if own else None
    if outcome not in ("clarify", "unavailable") or plan.get("intent") != "data" or not state.get("context") or state.get("route") == "safety" or \
            resolve.privacy_request(state.get("message", "")):
        return None
    ctx, last = state["context"], (state.get("last") or {}).get("filters")
    with contextlib.suppress(ValueError):
        if last and not filters.problem(filters.State.model_validate(last), ctx):
            return {"basis": "previous", "state": last}
    return {"basis": "start", "state": filters.start(ctx).model_dump(mode="json")}


def _shown(plan: dict, columns: list[str], rows: list[dict]) -> dict | None:
    """The areas of a list by one kind of area, in the order on the page, for "the second one"."""
    kinds = [d for d in plan.get("dimensions") or [] if d in semantic.AREA_DIMENSIONS and d in columns]
    names = list(dict.fromkeys(str(r[kinds[0]]) for r in rows if r.get(kinds[0]) not in (None, *UNRECORDED))) if len(kinds) == 1 else []
    return {"kind": kinds[0], "names": names[:10], "more": len(names) > 10} if names else None


def _top(state: State, plan: dict, columns: list[str], rows: list[dict]) -> dict | None:
    """The one area a ranking put first, when the question asked for one and nothing ties with it."""
    kinds = [d for d in plan.get("dimensions") or [] if d in semantic.AREA_DIMENSIONS]
    if len(kinds) != 1 or len(plan.get("dimensions") or []) != 1 or not rows or kinds[0] not in columns or not plan.get("sort"):
        return None
    order = (state.get("semantics") or {}).get("order_by")
    if len(rows) > 1 and (order not in columns or rows[0][order] == rows[1][order] or not limits.asks_one(state.get("message", ""))):
        return None
    if rows[0][kinds[0]] in UNRECORDED:
        return None
    return {"kind": kinds[0], "name": str(rows[0][kinds[0]])}


async def answer(state: State) -> dict:
    emit("status", {"step": "writing"})
    plan = state["plan"]
    rows, columns = state.get("rows", []), state.get("columns", [])
    gap = scope.check_turn(state)
    if gap:
        # The query covers something wider, narrower or other than the question: no figure, no
        # table and no query are shown.
        log.error("answer withheld: the query does not cover the requested scope")
        rows, columns = [], []
    # The table and the query pass the boundary before the answer is written, not after: a result
    # that may not be shown is not described either.
    table = response.public_table({"columns": columns, "rows": rows, "truncated": state.get("truncated", False)}) if rows else None
    query = response.public_query({"language": state.get("language"), "text": state["query"],
                                   "source": {"sql": "sql", "forecast": "forecast"}
                                   .get(state.get("language"), "")}) if state.get("query") and not gap else None
    withheld = (bool(rows) and table is None) or (bool(state.get("query")) and not gap and query is None)
    if withheld:
        log.error("result withheld at the boundary: %s", "table" if rows and table is None else "query")
        turn_metrics().set(guardrail="internal_data")
        state = {**state, "rows": [], "columns": [], "query": "", "outcome": "query_error"}
        rows, columns, table, query = [], [], None, None
    if table:
        emit("table", table)
    if query:
        emit("query", query)
    validation: dict = {"status": "not_needed", "problems": []}
    meta: dict = {}
    pending: dict = {}
    if gap:
        text, outcome = scope.limitation(gap, state.get("message", "")), "query_error"
        validation = {"status": "scope_violation", "problems": []}
    elif state.get("route") == "safety":
        # Fixed and code-written, whatever the planner said: never a model, never data.
        text, pending = safety.notice(state["message"], resolve.today_nyc(),
                                      place=_place_of(state))
        outcome = "clarify"
        validation = {"status": "guardrail", "problems": []}
    elif withheld:
        text, outcome = response.WITHHELD_REPLY, "query_error"
        validation = {"status": "boundary", "problems": []}
    elif state.get("route") == "pattern" and state.get("outcome") == "answered":
        text, outcome = safety.pattern_text(state["pattern"],
                                            state["pattern"].get("lang", "en")), "answered"
        validation = {"status": "code_built", "problems": []}
    elif state.get("route") == "pattern" and state.get("outcome") != "clarify":
        # The lookup failed or found no place: said by code, no model call.
        text = safety.pattern_unavailable(safety.language(state.get("message", "")))
        outcome = state.get("outcome") or "query_error"
    elif state.get("route") == "clarify" or state.get("outcome") == "clarify":
        text = plan.get("clarification") or state.get("answer") or \
            "Could you say a little more about what you'd like to know?"
        if not response.plain_sentence(text):  # a planner's words have no other check behind them
            text = response.SAFE_QUESTION
        outcome = "clarify"
    elif state.get("outcome") == "unavailable":
        # A forecast that doesn't exist for that request: fixed text, no model call.
        text, outcome = state.get("answer") or "", "unavailable"
    elif state.get("contract_violation"):
        # Code-written: no model call, nothing from the rejected result.
        text, outcome = CONTRACT_FAILURE_REPLY, "query_error"
        validation = {"status": "contract_violation", "problems": []}
    elif state.get("outcome") in ("no_valid_query", "query_error"):
        # The lookup failed: nothing is known, so nothing is written about it (no model call).
        text, outcome = response.QUERY_FAILED_REPLY, state["outcome"]
    elif plan.get("intent") in ("greeting", "off_topic", "definition") and not state.get("query"):
        # No figures, so nothing could check a model's words: said by code or by the glossary.
        lang, through = safety.language(state.get("message", "")), str(state["context"]["data_through"])
        outcome = "off_topic" if plan["intent"] == "off_topic" else "answered"
        text = standing.definition(state.get("message", ""), state.get("glossary") or [], lang) if plan["intent"] == "definition" else \
            (standing.greeting if plan["intent"] == "greeting" else standing.off_topic)(lang, through)
        validation = {"status": "code_built", "problems": []}
    else:
        ev = build_evidence(state)
        coded = _code_built_forecast(state, ev) or _code_built_data(state, ev)
        if coded is not None:
            text, meta, validation = coded
        else:
            text, meta, validation = await validated_answer(state, ev)
        outcome = state.get("outcome") or (
            "off_topic" if plan["intent"] == "off_topic" else "answered")
    req = quant.Request.from_dict(state.get("quant"))
    parts: dict = {}
    if req.any and plan.get("intent") == "forecast":
        if outcome == "answered":
            sections = _quant_sections(state, req)
            if sections:
                text = text.rstrip() + "\n\n" + "\n".join(sections)
        lineage, evaluation = state.get("lineage") or [], state.get("evaluation") or []
        parts = quant.parts(req, state.get("derived") or [],
                            lineage[0] if lineage else None,
                            evaluation[0] if evaluation else None, outcome)
        turn_metrics().set(parts=parts)
    if outcome == "answered" and plan.get("scope_note"):
        text = text.rstrip() + "\n\n" + plan["scope_note"]
    if safety.advice(text):
        # Defence in depth: whatever route or fallback wrote it, an answer that recommends a time
        # or states someone's risk is replaced by the fixed limitation (no further model call).
        text, pending = safety.notice(state.get("message", ""), resolve.today_nyc(),
                                      place=_place_of(state),
                                      lang=safety.language(state.get("message", "")))
        outcome, parts = "clarify", {}
        validation = {"status": "safety_guard", "problems": ["advice"]}
        turn_metrics().set(guardrail="advice")
    # The boundary: from here on only `shown` exists for the page, the cache, the conversation
    # and any replay. Text with internal data in it is replaced whole, whatever route wrote it.
    if outcome == "answered" and rows:
        only = _figures_only(state, build_evidence(state))
        instead = [f"{only}\n\n{plan['scope_note']}", only] if plan.get("scope_note") else [only]
    else:
        instead = [response.SAFE_QUESTION] if outcome == "clarify" else [] if state.get("query") else [response.NO_FIGURES_REPLY]
    shown, stopped = response.respond(text, *instead, outcome=outcome, status=validation["status"])
    if stopped:
        log.error("answer replaced at the boundary: %s", stopped)  # the rule's name only
        turn_metrics().set(guardrail="internal_data")
        meta, validation, parts = {}, {"status": shown.status, "claims": 0}, {}  # nothing of the rejected text is reported as given
        turn_metrics().set(parts=parts)
        if shown.text == response.SAFE_REPLY:
            outcome = "query_error"
    if shown.text == response.NO_FIGURES_REPLY:
        outcome = "unavailable"  # said as such, and not remembered as an answer
    text = shown.text
    record = response.InternalRecord(problems=validation.get("problems") or [], meta=meta,
                                     status=validation["status"], claims=validation.get("claims", 0))
    _emit_text(text)
    chart = None
    if plan.get("wants_chart") != "no" and outcome == "answered":
        spec = meta.get("chart")
        if state.get("route") == "pattern":
            spec = {"mark": "bar", "x": "hour", "y": columns[-1], "x_type": "ordinal"}
        if spec and validation["status"] not in ("code_built", "composed"):
            spec = {**spec, "title": chart_title(spec, columns)}  # never the model's own title
        chart = build_chart(spec, columns, rows)
        if state.get("route") == "pattern":
            chart = safety.pattern_chart(chart, state["pattern"], state["pattern"].get("lang", "en"))
    chart = response.public_chart(chart) if chart else None
    if chart:
        emit("chart", chart)
    turn_metrics().set(validation=validation["status"])

    offered = _offered(state, plan, outcome)
    if offered:
        emit_public("filters", offered)
    asked = (state.get("filtered") or {}).get("text") or state["message"]
    turn: Turn = {"question": asked, "standalone_question": plan["standalone_question"],
                  "route": state.get("route", ""), "language": state.get("language") or "",
                  "query": "" if gap else state.get("query") or "", "row_count": len(rows),
                  "answer": text[:600]}
    turns = (state.get("turns", []) + [turn])[-settings().history_turns:]
    out = {"answer": text, "chart": chart, "outcome": outcome, "turns": turns,
           "validation": record.public(), "parts": parts,
           # keep the checkpoint small: rows are not needed after the turn
           "rows": rows[:200]}
    # The only place conversation state is committed. A turn that never gets here (an
    # exception, a rate limit, a cancellation) or ends in an error outcome keeps the previous
    # committed forecast_slots and last exactly as they were.
    if outcome in COMMIT_OUTCOMES:
        out["forecast_slots"] = dict(state.get("turn_slots") or {})
        # A limitation leaves its choice open; any other committed turn closes it.
        out["safety_pending"] = pending
        if outcome == "answered" and plan.get("intent") in ("data", "forecast", "visit"):
            out["last"] = _last(state, plan, rows, columns)
    if outcome == "answered" or plan.get("intent") != "data":
        out["open"] = {}
    elif outcome in ("clarify", "unavailable") and state.get("route") != "safety" and not resolve.privacy_request(state["message"]):
        out["open"] = {"plan": {k: v for k, v in plan.items() if k != "clarification"}, "places": state.get("places") or [],
                       "limits": state.get("declined") or [], "alternative": state.get("alternative")}
    return out


def _quant_sections(state: State, req: quant.Request) -> list[str]:
    """Code-built parts of a quantitative forecast answer, from typed evidence only."""
    lines: list[str] = []
    derived = state.get("derived") or []
    if req.aggregations:
        if derived:
            lines.append("From the daily point forecasts (the likely-range bounds are never "
                         "added up):")
            lines += quant.derived_lines(derived, state.get("partial_note"), None)
        else:
            lines.append("The requested totals could not be computed and checked from these "
                         "forecast rows.")
    if req.weekly_interval:
        lines += (["", quant.WEEKLY_INTERVAL_TEXT] if lines else [quant.WEEKLY_INTERVAL_TEXT])
    multi = len(state.get("lineage") or state.get("evaluation") or []) > 1
    for lin in state.get("lineage") or []:
        block = quant.lineage_lines(lin)
        if multi and lin.get("crime_type"):
            block[0] = block[0].replace("Model lineage", f"Model lineage for {lin['crime_type']}")
        lines += ["", *block]
    for ev in state.get("evaluation") or []:
        block = quant.evaluation_lines(ev)
        if multi and ev.get("crime_type"):
            block[0] = f"{ev['crime_type']}: " + block[0]
        lines += ["", *block]
    return lines


# ── graph ────────────────────────────────────────────────────────────────────────────────


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("route", route_node)
    g.add_node("compiled_analyst", compiled_analyst)
    g.add_node("forecast_analyst", forecast_analyst)
    g.add_node("pattern_analyst", pattern_analyst)
    g.add_node("knowledge", knowledge)
    g.add_node("answer", answer)
    g.add_edge(START, "plan")
    g.add_edge("plan", "route")
    g.add_conditional_edges("route", after_route)
    for node in ("compiled_analyst", "forecast_analyst", "pattern_analyst", "knowledge"):
        g.add_edge(node, "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)
