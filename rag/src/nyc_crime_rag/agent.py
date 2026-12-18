"""The LangGraph agent: plan -> route -> specialist -> answer (DESIGN.md sections 3-5).

LLM calls per question: plan (1) + query writer (1, up to 3 on errors; data questions only)
+ answer (1). Routing, place resolution, retrieval, guards, forecasts and chart assembly are
code. Progress, tables, charts, queries and answer tokens are pushed to the API layer with
LangGraph's stream writer as custom events.
"""

from __future__ import annotations

import contextlib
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
from pydantic import Field

from nyc_crime_rag import answer_cache, contract, diagnostics, llm, prompts, resolve, semantic
from nyc_crime_rag.charts import build_chart
from nyc_crime_rag.compiler import Clarify, Compiled, comparison_windows, compile_plan, plan_period
from nyc_crime_rag.config import settings, today_ny, window_start
from nyc_crime_rag.evidence import Evidence, data_only_answer, validate_answer
from nyc_crime_rag.knowledge.lookup import _match as _lookup_match
from nyc_crime_rag.knowledge.lookup import aresolve_place
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics, semantics_for
from nyc_crime_rag.metrics import summarize as metric_summary
from nyc_crime_rag.observability import metrics as turn_metrics
from nyc_crime_rag.observability import problem_kinds, redact, stage
from nyc_crime_rag.tools import forecast, postgres, retrieval
from nyc_crime_rag.tools import places as place_tools
from nyc_crime_rag.tools.guards import (
    INCIDENT_TABLES,
    InvalidQuery,
    check_cypher,
    check_sql,
    clean_sql,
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
_TIMED_OUT = re.compile(r"time ?out|timed out|terminated", re.IGNORECASE)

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
    reason: str = ""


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
    # persisted across turns (checkpointer)
    turns: list[Turn]
    # per run
    plan: dict
    period_note: str | None  # how a relative period was read ("'last year' was read as ...")
    route: str  # graph | sql | forecast | visit | knowledge | none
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
    fallback: bool
    # The result did not have the shape the plan asks for: no answer is written from it.
    contract_violation: bool
    visit: dict | None  # visit route: the place, its areas, the day's forecast, nearby types
    # persisted: the previous turn's structured plan, resolved entities and query, so a
    # follow-up modifies it deterministically instead of re-reading a shortened answer
    last: dict
    # per run
    follow_up: list[str]  # fields a follow-up changed (empty: not a follow-up)
    reuse_places: bool
    semantics: dict  # ResultSemantics.as_dict() of the result
    params: dict  # bound query parameters (compiled path)
    description: dict  # exact parameters of a compiled query
    llm_sql: bool  # the long-tail LLM-written SQL fallback ran
    validation: dict  # {"status": passed | regenerated | data_only, "problems": [...]}
    caveats: list[str]


def emit(event: str, data: Any) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # a node called outside a graph run (unit tests): nothing to stream to
        return
    writer({"event": event, "data": data})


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
    pg_latest = None
    try:
        pg_latest = await postgres.latest_data_date()
    except Exception as exc:  # noqa: BLE001 - fall back to the graph's date
        log.warning("latest data date from Postgres failed: %s", exc)
    latest = pg_latest or graph_latest or today_ny()
    ctx = {"today": today_ny().isoformat(), "data_through": latest.isoformat(),
           "data_through_year": latest.year, "latest_full_year": latest.year - 1,
           "window_start": window_start().isoformat(), "graph_ok": graph_latest is not None,
           "graph_through": graph_latest.isoformat() if graph_latest else None,
           "graph_stale": bool(graph_latest and pg_latest and graph_latest < pg_latest),
           "dataset_version": dataset_version(pg_latest, graph_latest)}
    _ctx_cache = (time.time(), ctx)
    return ctx


def dataset_version(pg_latest: dt.date | None, graph_latest: dt.date | None) -> str:
    """Identifies the data a result came from; part of every cache key."""
    return f"pg:{pg_latest or 'na'};graph:{graph_latest or 'na'}"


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
        if t.get("answer"):
            lines.append(f"Answer given: {t['answer']}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


# ── ① plan ───────────────────────────────────────────────────────────────────────────────


async def plan_node(state: State) -> dict:
    emit("status", {"step": "planning"})
    ctx = await data_context()
    turns = state.get("turns", [])[-settings().history_turns:]
    system = prompts.PLAN_SYSTEM.format(**ctx)
    user = (f"Conversation so far:\n{_history(turns)}\n\n" if turns else "") + \
           f"Latest message: {state['message']}"
    model = llm.chat_model("low").with_structured_output(Plan, method="json_schema", strict=True)
    with stage("planner"):
        plan: Plan = await llm.invoke(model, [SystemMessage(system), HumanMessage(user)])
        turn_metrics().llm_calls += 1
    if plan.wants_chart == "no" and not _NO_CHART.search(state["message"]):
        plan.wants_chart = "auto"
    if plan.intent == "data" and not plan.other_dataset and (
            _SHOOTING.search(plan.standalone_question) or _SHOOTING.search(state["message"])):
        log.info("shooting question: routed to the shootings table")
        plan.other_dataset = True
    message = state["message"]
    planned = semantic.normalize(plan.model_dump(), message)
    # Deterministic resolution and validation: relative periods in New York time, catalog
    # crime types, borough aliases, ranking direction, allowlists (see resolve.py).
    today = resolve.today_nyc()
    checked = resolve.check_plan(planned, message, ctx, today)
    planned, period_note, clarification = checked.plan, checked.period_note, checked.clarification
    previous = (state.get("last") or {}).get("semantic")
    changed: list[str] = []
    reuse_places = False
    if semantic.is_follow_up(message, planned, previous):
        planned, changed = semantic.merge_follow_up(previous, planned, message,
                                                    types_in=resolve.crime_types_in_text)
        planned = semantic.normalize(planned, message)
        again = resolve.check_plan(planned, message, ctx, today, follow_up=True)
        planned = again.plan
        period_note = again.period_note or (period_note if "period" in changed else None)
        clarification = clarification or again.clarification
        reuse_places = "places" not in changed and bool((state.get("last") or {}).get("places"))
        log.info("follow-up: changed %s", changed or "nothing")
    if clarification and not planned.get("clarification"):
        planned = {**planned, "clarification": clarification}
    turn_metrics().set(follow_up=bool(changed), dataset_version=ctx.get("dataset_version"))
    return {
        "plan": planned, "context": ctx, "follow_up": changed, "reuse_places": reuse_places,
        # reset per-run fields (the checkpointer keeps the previous run's values)
        "places": [], "unresolved_places": [], "examples": [], "glossary": [], "profiles": [],
        "language": None, "query": None, "columns": [], "rows": [], "truncated": False,
        "attempts": 0, "error": None, "outcome": "", "answer": "", "chart": None,
        "fallback": False, "contract_violation": False,
        "visit": None, "semantics": {}, "params": {}, "description": {},
        "llm_sql": False, "validation": {}, "caveats": [], "period_note": period_note,
    }


# ── ② route ──────────────────────────────────────────────────────────────────────────────


async def route_node(state: State) -> dict:
    plan, ctx = state["plan"], state["context"]
    intent = plan["intent"]
    places, unresolved = [], []
    with stage("entity_resolution"):
        if state.get("reuse_places"):
            # A follow-up that didn't name a new place keeps the previous turn's resolved
            # entities exactly (no re-resolution that could pick a different match).
            places = list((state.get("last") or {}).get("places") or [])
        else:
            for name in plan.get("places", [])[:8]:
                try:
                    res = await aresolve_place(read_cypher, name)
                except (GraphUnavailable, CypherError):
                    res = {"primary": None}
                if res.get("ambiguous") and not plan.get("clarification"):
                    options = res["ambiguous"]
                    plan = {**plan, "clarification": (
                        f'"{name}" matches several neighborhoods: '
                        + ", ".join(options[:-1]) + f" and {options[-1]}. Which one do you "
                        "mean (or say \"all of them\")?")}
                if res.get("primary"):
                    places.append({"mentioned": name, **{k: v for k, v in res.items()
                                                         if k != "ambiguous"}})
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
    if unresolved and intent in ("data", "forecast") and not plan.get("clarification"):
        # Never answer for fewer places than were asked about without saying so.
        names = ", ".join(f'"{u}"' for u in unresolved)
        plan = {**plan, "clarification": (
            f"I couldn't find {names} among New York City's neighborhoods, precincts, council "
            "districts or boroughs. Could you give a neighborhood name, a precinct number or a "
            "street address?")}
    route = semantic.route(plan, ctx)
    turn_metrics().set(route=route)
    if route not in ("none", "clarify") and (state.get("period_note") or places):
        # Show how the question was read before the answer arrives.
        emit("resolved", {
            "period": (f"{plan['time_start']} to {plan['time_end']}"
                       if plan.get("time_start") and plan.get("time_end") else None),
            "note": state.get("period_note"),
            "places": [{"mentioned": p.get("mentioned"), "name": p["primary"]["name"],
                        "type": p["primary"]["area_type"]} for p in places]})
    return {"route": route, "places": places, "unresolved_places": unresolved, "plan": plan}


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
            "point": {"label": string.capwords(hit["label"].split(",")[0]), "lat": hit["lat"],
                      "lon": hit["lon"]}}


def after_route(state: State) -> str:
    return {"graph": "graph_analyst", "compiled": "compiled_analyst", "sql": "sql_analyst",
            "forecast": "forecast_analyst", "visit": "visit_analyst", "knowledge": "knowledge",
            "clarify": "answer", "none": "answer"}[state["route"]]


# ── shared retrieval ─────────────────────────────────────────────────────────────────────


async def _retrieve(question: str, examples: int, glossary: int, places: list[dict]) -> dict:
    """Top examples/glossary for the question + profiles of the resolved places."""
    out = {"examples": [], "glossary": [], "profiles": []}
    with stage("retrieval") as st:
        try:
            out = await _retrieve_inner(question, examples, glossary, places)
        except Exception as exc:  # noqa: BLE001 - retrieval is an aid; answer without it
            log.warning("retrieval failed: %s", exc)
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
        line = (f'- "{p["mentioned"]}" -> {kind[prim["area_type"]]} '
                f'{prim["name"]!r} (id {prim["id"]}, label {prim["label"]})')
        if p.get("point"):
            line = (f'- "{p["mentioned"]}" -> the building/address {p["point"]["label"]!r}, '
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


# ── graph analyst ────────────────────────────────────────────────────────────────────────


async def graph_analyst(state: State) -> dict:
    emit("status", {"step": "searching_graph"})
    plan, ctx, s = state["plan"], state["context"], settings()
    q = plan["standalone_question"]
    got = await _retrieve(q, examples=3, glossary=2, places=state["places"])
    system = prompts.CYPHER_SYSTEM.format(schema=prompts.GRAPH_SCHEMA.format(**ctx))
    examples = "\n\n".join(f"Q: {e['question']}\n{e['cypher']}" for e in got["examples"])
    prior = [t for t in state.get("turns", [])[-3:] if t.get("language") == "cypher"]
    base = (f"Resolved places:\n{_places_text(state['places'], state['unresolved_places'])}\n\n"
            f"Similar questions with working queries:\n{examples}\n\n"
            + (f"Earlier queries in this conversation (start from one if the question builds on "
               f"it):\n{_history(prior)}\n\n" if prior else "")
            + f"Question: {q}")
    model = llm.chat_model("medium")
    error = None
    for attempt in range(1, s.max_query_attempts + 1):
        user = base + (f"\n\nThe previous query failed:\n{error}\nWrite a corrected query."
                       if error else "")
        with stage("query_compilation"):
            reply = await llm.invoke(model, [SystemMessage(system), HumanMessage(user)])
            turn_metrics().llm_calls += 1
        try:
            cypher = check_cypher(reply.content, s.max_result_rows)
            with stage("query_execution"):
                rows = await read_cypher(cypher)
        except InvalidQuery as exc:
            error = f"Rejected before running: {exc}"
            log.warning("cypher attempt %d rejected: %s", attempt, redact(exc))
            continue
        except CypherError as exc:
            if _TIMED_OUT.search(str(exc)):
                # A whole-city scan (a year of every crime) can outlast the graph's time limit;
                # rewriting it won't help, and Postgres answers the same question in a second.
                log.warning("cypher attempt %d timed out; falling back to SQL", attempt)
                return {"fallback": True, **got}
            error = f"Neo4j error: {exc}"
            log.warning("cypher attempt %d failed: %s", attempt, redact(exc))
            continue
        except GraphUnavailable:
            log.warning("graph unavailable; falling back to SQL")
            return {"fallback": True, **got}
        columns = list(rows[0].keys()) if rows else []
        columns, rows, stripped = strip_locations(columns, rows)
        if stripped:
            log.warning("cypher result: removed incident locations")
        truncated = len(rows) >= s.max_result_rows
        caveats = []
        if ctx.get("graph_stale"):
            caveats.append(f"The crime graph currently holds data through {ctx['graph_through']}, "
                           f"behind the complaint records (through {ctx['data_through']}).")
        return {**got, "language": "cypher", "query": cypher, "columns": columns,
                "rows": rows[: s.max_result_rows], "truncated": truncated,
                "attempts": attempt, "outcome": "answered", "caveats": caveats}
    return {**got, "language": "cypher", "query": None, "attempts": s.max_query_attempts,
            "error": error, "outcome": "no_valid_query"}


def after_graph(state: State) -> str:
    return "sql_analyst" if state.get("fallback") else "answer"


# ── compiled analyst (deterministic SQL, the default path) ───────────────────────────────


async def compiled_analyst(state: State) -> dict:
    """The semantic plan compiled to parameterised SQL; no LLM writes this query."""
    emit("status", {"step": "querying_sql"})
    plan, ctx, s = state["plan"], state["context"], settings()
    with stage("query_compilation") as st:
        compiled = compile_plan(plan, state.get("places", []), ctx)
        if compiled is None:
            st.fail("declined")
    if isinstance(compiled, Compiled):
        try:
            # Defence in depth: compiled SQL passes the same read-only guard as LLM SQL.
            check_sql(compiled.sql)
        except InvalidQuery as exc:
            log.error("compiled SQL failed the read-only guard: %s", exc)
            compiled = None
    if compiled is None:
        log.info("compiler declined the plan; using the guarded LLM SQL writer")
        return {"fallback": True}
    if isinstance(compiled, Clarify):
        return {"outcome": "clarify", "error": None, "answer": compiled.question,
                "plan": {**plan, "clarification": compiled.question}}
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
        log.warning("compiled query failed: %s", redact(exc))
        return {"language": "sql", "query": postgres.render(compiled.sql, compiled.params),
                "attempts": 1, "error": "the query failed", "outcome": "query_error"}
    problems = contract.violations(plan, columns, compiled.semantics, compiled.description)
    if problems:
        # The rows answer a different question than the plan asked: never write an answer
        # from them (plan fields and column names only in the log, never the question).
        log.error("compiled result does not have the shape the plan asks for: %s", problems)
        return _contract_failure(attempts=1)
    got = await _retrieve(plan["standalone_question"], examples=0, glossary=2,
                          places=state.get("places", []))
    caveats = _dataset_caveats(plan, ctx)
    return {**got, "language": "sql", "query": postgres.render(compiled.sql, compiled.params),
            "params": compiled.params, "description": compiled.description,
            "semantics": compiled.semantics.as_dict(), "columns": columns, "rows": rows,
            "truncated": truncated, "attempts": 1, "outcome": "answered", "caveats": caveats}


CONTRACT_FAILURE = "the result did not match the question"
CONTRACT_FAILURE_REPLY = (
    "I couldn't produce a result with the breakdown and figures this question asks for, so I "
    "won't answer it from a partial result. Try asking for fewer things at once (for example "
    "one period, or one measure).")


def _contract_failure(attempts: int) -> dict:
    """A controlled error: the rows (if any) are dropped and no answer is written from them."""
    return {"language": "sql", "query": None, "columns": [], "rows": [], "truncated": False,
            "attempts": attempts, "error": CONTRACT_FAILURE, "outcome": "query_error",
            "contract_violation": True}


def after_compiled(state: State) -> str:
    return "sql_analyst" if state.get("fallback") else "answer"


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


# ── SQL analyst (sql_chatbot's pipeline) ─────────────────────────────────────────────────


async def sql_analyst(state: State) -> dict:
    emit("status", {"step": "querying_sql"})
    plan, s = state["plan"], settings()
    q = plan["standalone_question"]
    got = {}
    if not state.get("glossary"):
        got = await _retrieve(q, examples=0, glossary=2, places=state.get("places", []))
    schema = await postgres.fetch_schema()
    base = f"Schema:\n{schema}\n\n"
    with_sql = [t for t in state.get("turns", [])[-s.history_turns:]
                if t.get("language") == "sql" and t.get("query")]
    if with_sql:  # same wording as sql_chatbot's generateSQL()
        base += ("Earlier questions in this conversation and the SQL that answered them (oldest "
                 "first). If the question builds on one of them, start from that query and change "
                 f"only what the question asks:\n\n{_history(with_sql)}\n\n")
    base += f"Question: {q}"
    model = llm.chat_model("medium")
    error = None
    contract_failed = False
    for attempt in range(1, s.max_query_attempts + 1):
        user = base + (f"\n\nPrevious query failed validation with this error:\n{error}\n"
                       "Please fix the query." if error else "")
        with stage("query_compilation"):
            reply = await llm.invoke(model, [SystemMessage(prompts.SQL_SYSTEM_PROMPT),
                                              HumanMessage(user)])
            turn_metrics().llm_calls += 1
        sql = clean_sql(reply.content)
        if sql is None:
            return {**got, "language": "sql", "query": None, "attempts": attempt,
                    "error": "INVALID_REQUEST", "outcome": "no_valid_query"}
        try:
            sql = check_sql(sql)
        except InvalidQuery as exc:
            error = str(exc)
            log.warning("sql attempt %d rejected: %s", attempt, redact(exc))
            continue
        error = await postgres.explain(sql)
        if error:
            log.warning("sql attempt %d failed EXPLAIN: %s", attempt, redact(error))
            continue
        try:
            with stage("query_execution"):
                async with postgres.connection() as conn:
                    columns, rows, truncated = await postgres.fetch(conn, sql)
            if INCIDENT_TABLES.search(sql):
                columns, rows, stripped = strip_locations(columns, rows)
                if stripped:
                    log.warning("sql result: removed incident locations")
        except Exception as exc:  # noqa: BLE001 - e.g. statement_timeout
            return {**got, "language": "sql", "query": sql, "attempts": attempt,
                    "error": str(exc)[:500], "outcome": "query_error"}
        problems = contract.fallback_violations(plan, columns, rows,
                                                state.get("context"))
        if problems:
            # Rows that answer a smaller question ("which neighborhoods" as one citywide
            # total) are never answered. Only the violations (fixed text in the plan's own
            # vocabulary, no result data) go back to the writer for the next attempt.
            contract_failed = True
            error = ("The query ran, but its result does not have the shape this question "
                     "needs: " + "; ".join(problems) + ".")
            log.warning("sql attempt %d failed the plan contract: %s", attempt, problems)
            continue
        contract_failed = False
        turn_metrics().set(llm_sql_fallback=True)
        return {**got, "language": "sql", "query": sql, "columns": columns, "rows": rows,
                "truncated": truncated, "attempts": attempt, "outcome": "answered",
                "llm_sql": True, "caveats": _dataset_caveats(plan, state["context"])}
    if contract_failed:
        return {**got, **_contract_failure(attempts=s.max_query_attempts)}
    return {**got, "language": "sql", "query": None, "attempts": s.max_query_attempts,
            "error": error, "outcome": "no_valid_query"}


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


async def forecast_analyst(state: State) -> dict:
    """Forecasts for every requested area (or citywide), each row labelled with its area."""
    emit("status", {"step": "forecasting"})
    plan = state["plan"]
    with stage("query_execution"):
        first, last = await forecast.forecast_coverage()
    today = today_ny()
    try:
        start = dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start") else today + dt.timedelta(days=1)
        end = dt.date.fromisoformat(plan["time_end"]) if plan.get("time_end") else start + dt.timedelta(days=6)
    except ValueError:
        start, end = today + dt.timedelta(days=1), today + dt.timedelta(days=7)
    asked = (start, end)
    start, end = max(start, first), min(end, last)
    areas = [p["primary"] for p in state.get("places", []) if p.get("primary")]
    if len(areas) > MAX_FORECAST_AREAS:
        q = f"I can compare forecasts for at most {MAX_FORECAST_AREAS} areas at once; which ones?"
        return {"outcome": "clarify", "answer": q, "plan": {**plan, "clarification": q}}
    if start > end:
        return {"language": "forecast", "attempts": 1, "outcome": "no_valid_query",
                "error": (f"no forecasts for {asked[0]} to {asked[1]}: forecasts are available "
                          f"from {first} to {last}")}
    targets = areas or [None]
    columns: list[str] = []
    rows: list[dict] = []
    truncated = False
    with stage("query_execution"):
        for area in targets:
            label = area["name"] if area else "New York City"
            if plan.get("crime_types"):
                cols, part, trunc = await forecast.crime_type_forecast(
                    area, plan["crime_types"], start, end)
            else:
                cols, part, trunc = await forecast.total_forecast(area, start, end)
            columns = ["area", *cols]
            rows += [{"area": label, **r} for r in part]
            truncated = truncated or trunc
    source = ("studio_area_snapshot (per crime type)" if plan.get("crime_types")
              else "predictions (total crimes)")
    names = [a["name"] for a in areas] or ["citywide"]
    query = (f"forecast source={source}; areas={names}; "
             f"crime_types={plan.get('crime_types') or 'all'}; dates={start}..{end}; "
             f"forecasts available {first}..{last}")
    caveats = []
    if (start, end) != asked:
        caveats.append(f"Forecasts are only available from {first} to {last}; the period was "
                       f"limited to {start} to {end}.")
    missing = [a["name"] for a in areas if not any(r["area"] == a["name"] for r in rows)]
    if missing:
        caveats.append("No forecast rows for: " + ", ".join(missing) + ".")
    got = await _retrieve(plan["standalone_question"], examples=0, glossary=1,
                          places=state.get("places", []))
    return {**got, "language": "forecast", "query": query, "columns": columns, "rows": rows,
            "truncated": truncated, "attempts": 1, "outcome": "answered", "error": None,
            "semantics": FORECAST_SEMANTICS.as_dict(), "caveats": caveats,
            "description": {"dataset": "forecast", "areas": names,
                            "period": f"{start} to {end}",
                            "crime_types": plan.get("crime_types") or ["all"]}}


# ── visit: when to go somewhere ──────────────────────────────────────────────────────────


async def visit_analyst(state: State) -> dict:
    """"Best time to go to <building / place> on <date>": reported crime by hour around the
    building (or across the area), for that weekday, over the latest years of data, plus the
    area's forecast for that day."""
    emit("status", {"step": "locating"})
    plan, ctx = state["plan"], state["context"]
    today = today_ny()
    try:
        day = (dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start")
               else today + dt.timedelta(days=1))
    except ValueError:
        day = today + dt.timedelta(days=1)
    found = state.get("places", [])
    place = next((p for p in found if p.get("point")), None) or (found[0] if found else None)
    if not place:
        return {"outcome": "no_valid_query", "attempts": 0,
                "error": "could not find that place in New York City; try a street address, "
                         "a building name or a neighborhood"}
    area, point = place["primary"], place.get("point")
    data_through = dt.date.fromisoformat(str(ctx["data_through"]))
    start, end = place_tools.window(data_through)
    try:
        columns, rows, top, query = await place_tools.crime_by_hour(
            day, start, end, lat=point and point["lat"], lon=point and point["lon"],
            area=None if point else area)
    except Exception as exc:  # noqa: BLE001 - a failed lookup is a failed answer, not a crash
        log.warning("visit query failed: %s", redact(exc))
        return {"outcome": "query_error", "attempts": 1, "error": "the crime lookup failed"}
    first, last = await forecast.forecast_coverage()
    week, for_day = [], None
    if first <= day <= last:
        lo, hi = max(first, day - dt.timedelta(days=3)), min(last, day + dt.timedelta(days=3))
        _, week, _ = await forecast.total_forecast(area, lo, hi)
        for_day = next((r for r in week if r["date"] == day.isoformat()), None)
    pct = next((c for c in place["candidates"] if c["area_type"] == "precinct"), None)
    visit = {
        "place": point["label"] if point else area["name"],
        "scope": (f"reported crimes within {place_tools.RADIUS_M} m of it" if point
                  else f"reported crimes across the whole {area['area_type'].replace('_', ' ')}"),
        "in_area": f"{area['name']} ({area['area_type'].replace('_', ' ')})",
        "precinct": pct["name"] if pct else None,
        "day": f"{day.strftime('%A')} {day.isoformat()}",
        "hours_from": f"{start} to {data_through} ({place_tools.YEARS} years; reports with an "
                      "unknown time, recorded as midnight, are left out)",
        "top_crime_types_there": top,
        "forecast_covers": (f"the whole {area['name']} "
                            f"{area['area_type'].replace('_', ' ')}, not just around the place"),
        "area_forecast_for_day": for_day,
        "area_forecast_compared": _compare_day(for_day, week),
        "area_forecast_nearby_days": week,
        "forecasts_available": f"{first} to {last}",
    }
    return {"language": "sql", "query": query, "columns": columns, "rows": rows,
            "truncated": False, "attempts": 1, "outcome": "answered", "error": None,
            "visit": visit}


def _compare_day(for_day: dict | None, week: list[dict]) -> str | None:
    """The day's forecast against the nearby days, computed here so the answer can't misread
    a middling day as a high one."""
    others = [r["predicted_crimes"] for r in week if for_day and r["date"] != for_day["date"]]
    if not for_day or not others:
        return None
    v = float(for_day["predicted_crimes"])
    avg = sum(float(o) for o in others) / len(others)
    higher = sum(float(o) > v for o in others)
    rel = ("about the same as" if abs(v - avg) < 0.05 * avg
           else "above" if v > avg else "below")
    return (f"{v:g} predicted, {rel} the {len(others)} nearby days' average of {avg:.1f}; "
            f"{higher} of those {len(others)} days are predicted higher")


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
    entities = []
    for p in state.get("places", []):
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
        query=state.get("query"),
        params={k: (v.isoformat() if isinstance(v, dt.date) else v)
                for k, v in (state.get("params") or {}).items()},
        columns=columns, rows=rows, row_count=len(rows),
        truncated=bool(state.get("truncated")), semantics=sem.as_dict(),
        summary=metric_summary(columns, rows, sem, bool(state.get("truncated"))),
        caveats=notes, crime_types=list(plan.get("crime_types") or []),
        extra={"visit": state["visit"]} if state.get("visit") else {},
        comparison=comparison,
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
    elif state.get("outcome") in ("no_valid_query", "query_error"):
        parts.append(f"No valid result: {state.get('error')}. Apologise briefly and suggest a "
                     "rephrasing; do not guess numbers.")
    elif ev.caveats:
        parts.append("Relevant notes:\n" + "\n".join(f"- {c}" for c in ev.caveats))
    if plan["intent"] == "visit" and state.get("visit"):
        parts.append(prompts.VISIT_INSTRUCTIONS)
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
        problems = contract + problems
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
        problems2 = contract2 + problems2
        if problems2:
            st.fail("rejected")
    if not problems2:
        return text2, meta2, {"status": "regenerated", "problems": problems,
                              "claims": len(checked2)}
    log.warning("regenerated answer rejected too: %s; returning the data-only answer",
                problem_kinds(problems2))
    _log_fingerprint(2, text2, ev, meta2.get("claims"))
    return data_only_answer(ev), meta, {"status": "data_only", "problems": problems + problems2,
                                        "claims": 0}


def _last(state: State, plan: dict, rows: list[dict], columns: list[str]) -> dict:
    """What a follow-up may build on: the structured plan, resolved entities and query."""
    places = [{k: p[k] for k in ("mentioned", "primary", "candidates", "point") if k in p}
              for p in state.get("places", [])]
    return {
        "semantic": {k: v for k, v in plan.items() if k != "clarification"},
        "places": places, "language": state.get("language") or "",
        "query": state.get("query") or "",
        "params": {k: (v.isoformat() if isinstance(v, dt.date) else v)
                   for k, v in (state.get("params") or {}).items()},
        "dataset_version": state["context"].get("dataset_version"),
        "result_ref": answer_cache.result_ref(columns, rows), "columns": columns,
    }


async def answer(state: State) -> dict:
    emit("status", {"step": "writing"})
    plan = state["plan"]
    rows, columns = state.get("rows", []), state.get("columns", [])
    if rows:
        emit("table", {"columns": columns, "rows": rows, "truncated": state.get("truncated", False)})
    if state.get("query"):
        emit("query", {"language": state.get("language"), "text": state["query"],
                       "source": {"cypher": "graph", "sql": "sql", "forecast": "forecast"}
                       .get(state.get("language"), "")})
    validation: dict = {"status": "not_needed", "problems": []}
    meta: dict = {}
    if state.get("route") == "clarify" or state.get("outcome") == "clarify":
        text = plan.get("clarification") or state.get("answer") or \
            "Could you say a little more about what you'd like to know?"
        outcome = "clarify"
    elif state.get("contract_violation"):
        # Code-written: no model call, nothing from the rejected result.
        text, outcome = CONTRACT_FAILURE_REPLY, "query_error"
        validation = {"status": "contract_violation", "problems": []}
    else:
        ev = build_evidence(state)
        text, meta, validation = await validated_answer(state, ev)
        outcome = state.get("outcome") or (
            "off_topic" if plan["intent"] == "off_topic" else "answered")
    _emit_text(text)
    chart = None
    if plan.get("wants_chart") != "no" and outcome == "answered":
        spec = meta.get("chart")
        if state.get("route") == "visit" and len(columns) > 1:
            # Always the hourly bars for that weekday: the point of a "when to go" answer.
            spec = {"mark": "bar", "x": "hour", "y": columns[1], "x_type": "ordinal",
                    "title": f"Reported crimes by hour on {columns[1].removeprefix('crimes_on_')}"}
        chart = build_chart(spec, columns, rows)
    if chart:
        emit("chart", chart)
    turn_metrics().set(validation=validation["status"])

    turn: Turn = {"question": state["message"], "standalone_question": plan["standalone_question"],
                  "route": state.get("route", ""), "language": state.get("language") or "",
                  "query": state.get("query") or "", "row_count": len(rows), "answer": text[:600]}
    turns = (state.get("turns", []) + [turn])[-settings().history_turns:]
    last = state.get("last") or {}
    if outcome == "answered" and plan.get("intent") in ("data", "forecast", "visit"):
        last = _last(state, plan, rows, columns)
    return {"answer": text, "chart": chart, "outcome": outcome, "turns": turns, "last": last,
            "validation": validation,
            # keep the checkpoint small: rows are not needed after the turn
            "rows": rows[:200]}


# ── graph ────────────────────────────────────────────────────────────────────────────────


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("route", route_node)
    g.add_node("graph_analyst", graph_analyst)
    g.add_node("compiled_analyst", compiled_analyst)
    g.add_node("sql_analyst", sql_analyst)
    g.add_node("forecast_analyst", forecast_analyst)
    g.add_node("visit_analyst", visit_analyst)
    g.add_node("knowledge", knowledge)
    g.add_node("answer", answer)
    g.add_edge(START, "plan")
    g.add_edge("plan", "route")
    g.add_conditional_edges("route", after_route)
    g.add_conditional_edges("graph_analyst", after_graph)
    g.add_conditional_edges("compiled_analyst", after_compiled)
    for node in ("sql_analyst", "forecast_analyst", "visit_analyst", "knowledge"):
        g.add_edge(node, "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)
