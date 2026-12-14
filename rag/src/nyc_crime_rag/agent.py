"""The LangGraph agent: plan -> route -> specialist -> answer (DESIGN.md sections 3-5).

LLM calls per question: plan (1) + query writer (1, up to 3 on errors; data questions only)
+ answer (1). Routing, place resolution, retrieval, guards, forecasts and chart assembly are
code. Progress, tables, charts, queries and answer tokens are pushed to the API layer with
LangGraph's stream writer as custom events.
"""

from __future__ import annotations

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
from pydantic import BaseModel, Field

from nyc_crime_rag import llm, prompts
from nyc_crime_rag.charts import build_chart
from nyc_crime_rag.config import settings, today_ny, window_start
from nyc_crime_rag.knowledge.lookup import _match as _lookup_match
from nyc_crime_rag.knowledge.lookup import aresolve_place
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


class Plan(BaseModel):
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
    visit: dict | None  # visit route: the place, its areas, the day's forecast, nearby types


def emit(event: str, data: Any) -> None:
    get_stream_writer()({"event": event, "data": data})


# ── context ──────────────────────────────────────────────────────────────────────────────

_ctx_cache: tuple[float, dict] | None = None


async def data_context() -> dict:
    """Latest data date etc., cached for 10 minutes (graph first, Postgres if it is down)."""
    global _ctx_cache
    if _ctx_cache and time.time() - _ctx_cache[0] < 600:
        return _ctx_cache[1]
    try:
        rows = await read_cypher("MATCH (d:Date) RETURN toString(max(d.date)) AS latest")
        latest = dt.date.fromisoformat(rows[0]["latest"])
        graph_ok = True
    except (GraphUnavailable, CypherError):
        latest = await postgres.latest_data_date() or today_ny()
        graph_ok = False
    ctx = {"today": today_ny().isoformat(), "data_through": latest.isoformat(),
           "data_through_year": latest.year, "latest_full_year": latest.year - 1,
           "window_start": window_start().isoformat(), "graph_ok": graph_ok}
    _ctx_cache = (time.time(), ctx)
    return ctx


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
    plan: Plan = await llm.invoke(model, [SystemMessage(system), HumanMessage(user)])
    if plan.wants_chart == "no" and not _NO_CHART.search(state["message"]):
        plan.wants_chart = "auto"
    if plan.intent == "data" and not plan.other_dataset and (
            _SHOOTING.search(plan.standalone_question) or _SHOOTING.search(state["message"])):
        log.info("shooting question: routed to the shootings table")
        plan.other_dataset = True
    return {
        "plan": plan.model_dump(), "context": ctx,
        # reset per-run fields (the checkpointer keeps the previous run's values)
        "places": [], "unresolved_places": [], "examples": [], "glossary": [], "profiles": [],
        "language": None, "query": None, "columns": [], "rows": [], "truncated": False,
        "attempts": 0, "error": None, "outcome": "", "answer": "", "chart": None,
        "fallback": False, "visit": None,
    }


# ── ② route ──────────────────────────────────────────────────────────────────────────────


def _before_window(plan: dict, ctx: dict) -> bool:
    start = plan.get("time_start")
    try:
        return bool(start) and dt.date.fromisoformat(start) < dt.date.fromisoformat(ctx["window_start"])
    except ValueError:
        return False


async def route_node(state: State) -> dict:
    plan, ctx = state["plan"], state["context"]
    intent = plan["intent"]
    places, unresolved = [], []
    if plan.get("places"):
        for name in plan["places"][:4]:
            try:
                res = await aresolve_place(read_cypher, name)
            except (GraphUnavailable, CypherError):
                res = {"primary": None}
            if res.get("primary"):
                places.append({"mentioned": name, **res})
            else:
                unresolved.append(name)
    if intent != "off_topic":
        # Buildings, venues and addresses: geocoded to a point, then placed in its areas. A
        # place name the area lookup couldn't resolve is tried as a building too: the planner
        # doesn't always file "One Trade Center" under buildings.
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
        log.info("off_topic overridden to data: places %s resolve in NYC",
                 [p["mentioned"] for p in places])
        intent = "data"
        plan = {**plan, "intent": "data"}
    if intent in ("greeting", "off_topic"):
        route = "none"
    elif intent == "definition":
        route = "knowledge"
    elif intent == "forecast":
        route = "forecast"
    elif intent == "visit":
        route = "visit"
    elif (plan.get("about_arrests") or plan.get("about_people") or plan.get("other_dataset")
          or _before_window(plan, ctx) or not ctx.get("graph_ok", True)):
        # Pre-window: the WHOLE question goes to SQL (design decision). Arrests, shootings,
        # subway ridership and victim / suspect profiles are only in Postgres: the graph holds complaints, which carry no
        # arrest flag in NYC, and no demographics.
        route = "sql"
    else:
        route = "graph"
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
    return {"graph": "graph_analyst", "sql": "sql_analyst", "forecast": "forecast_analyst",
            "visit": "visit_analyst", "knowledge": "knowledge", "none": "answer"}[state["route"]]


# ── shared retrieval ─────────────────────────────────────────────────────────────────────


async def _retrieve(question: str, examples: int, glossary: int, places: list[dict]) -> dict:
    """Top examples/glossary for the question + profiles of the resolved places."""
    out = {"examples": [], "glossary": [], "profiles": []}
    try:
        vec = await retrieval.embed_question(question)
        if examples:
            out["examples"] = await retrieval.search("ExampleQuery", vec, examples)
        if glossary:
            out["glossary"] = await retrieval.search("GlossaryEntry", vec, glossary)
        out["profiles"] = await retrieval.profiles_by_id(
            [p["primary"]["profile_id"] for p in places])
    except Exception as exc:  # noqa: BLE001 - retrieval is an aid; answer without it
        log.warning("retrieval failed: %s", exc)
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
        reply = await llm.invoke(model, [SystemMessage(system), HumanMessage(user)])
        try:
            cypher = check_cypher(reply.content, s.max_result_rows)
            rows = await read_cypher(cypher)
        except InvalidQuery as exc:
            error = f"Rejected before running: {exc}"
            log.warning("cypher attempt %d rejected: %s", attempt, exc)
            continue
        except CypherError as exc:
            if _TIMED_OUT.search(str(exc)):
                # A whole-city scan (a year of every crime) can outlast the graph's time limit;
                # rewriting it won't help, and Postgres answers the same question in a second.
                log.warning("cypher attempt %d timed out; falling back to SQL", attempt)
                return {"fallback": True, **got}
            error = f"Neo4j error: {exc}"
            log.warning("cypher attempt %d failed: %s", attempt, str(exc)[:300])
            continue
        except GraphUnavailable:
            log.warning("graph unavailable; falling back to SQL")
            return {"fallback": True, **got}
        columns = list(rows[0].keys()) if rows else []
        columns, rows, stripped = strip_locations(columns, rows)
        if stripped:
            log.warning("cypher result: removed incident locations")
        truncated = len(rows) >= s.max_result_rows
        return {**got, "language": "cypher", "query": cypher, "columns": columns,
                "rows": rows[: s.max_result_rows], "truncated": truncated,
                "attempts": attempt, "outcome": "answered"}
    return {**got, "language": "cypher", "query": None, "attempts": s.max_query_attempts,
            "error": error, "outcome": "no_valid_query"}


def after_graph(state: State) -> str:
    return "sql_analyst" if state.get("fallback") else "answer"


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
    for attempt in range(1, s.max_query_attempts + 1):
        user = base + (f"\n\nPrevious query failed validation with this error:\n{error}\n"
                       "Please fix the query." if error else "")
        reply = await llm.invoke(model, [SystemMessage(prompts.SQL_SYSTEM_PROMPT),
                                          HumanMessage(user)])
        sql = clean_sql(reply.content)
        if sql is None:
            return {**got, "language": "sql", "query": None, "attempts": attempt,
                    "error": "INVALID_REQUEST", "outcome": "no_valid_query"}
        try:
            sql = check_sql(sql)
        except InvalidQuery as exc:
            error = str(exc)
            log.warning("sql attempt %d rejected: %s", attempt, exc)
            continue
        error = await postgres.explain(sql)
        if error:
            log.warning("sql attempt %d failed EXPLAIN: %s", attempt, error[:300])
            continue
        try:
            async with postgres.connection() as conn:
                columns, rows, truncated = await postgres.fetch(conn, sql)
            if INCIDENT_TABLES.search(sql):
                columns, rows, stripped = strip_locations(columns, rows)
                if stripped:
                    log.warning("sql result: removed incident locations")
        except Exception as exc:  # noqa: BLE001 - e.g. statement_timeout
            return {**got, "language": "sql", "query": sql, "attempts": attempt,
                    "error": str(exc)[:500], "outcome": "query_error"}
        return {**got, "language": "sql", "query": sql, "columns": columns, "rows": rows,
                "truncated": truncated, "attempts": attempt, "outcome": "answered"}
    return {**got, "language": "sql", "query": None, "attempts": s.max_query_attempts,
            "error": error, "outcome": "no_valid_query"}


# ── forecast analyst (code only) ─────────────────────────────────────────────────────────


async def forecast_analyst(state: State) -> dict:
    emit("status", {"step": "forecasting"})
    plan = state["plan"]
    first, last = await forecast.forecast_coverage()
    today = today_ny()
    try:
        start = dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start") else today + dt.timedelta(days=1)
        end = dt.date.fromisoformat(plan["time_end"]) if plan.get("time_end") else start + dt.timedelta(days=6)
    except ValueError:
        start, end = today + dt.timedelta(days=1), today + dt.timedelta(days=7)
    start, end = max(start, first), min(end, last)
    area = state["places"][0]["primary"] if state.get("places") else None
    if plan.get("crime_types"):
        columns, rows, truncated = await forecast.crime_type_forecast(
            area, plan["crime_types"], start, end)
        source = "studio_area_snapshot (per crime type)"
    else:
        columns, rows, truncated = await forecast.total_forecast(area, start, end)
        source = "predictions (total crimes)"
    query = (f"forecast source={source}; area={area['name'] if area else 'citywide'}; "
             f"crime_types={plan.get('crime_types') or 'all'}; dates={start}..{end}; "
             f"forecasts available through {last}")
    got = await _retrieve(plan["standalone_question"], examples=0, glossary=1,
                          places=state.get("places", []))
    return {**got, "language": "forecast", "query": query, "columns": columns, "rows": rows,
            "truncated": truncated, "attempts": 1,
            "outcome": "answered" if start <= end else "no_valid_query",
            "error": None if start <= end else f"no forecasts for that period (available "
                                               f"{first}..{last})"}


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
        log.warning("visit query failed: %s", exc)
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


def _is_num(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def summarize(columns: list[str], rows: list[dict]) -> dict:
    """Exact figures over ALL rows (the LLM sees at most llm_rows of them).

    The LLM added up a 12-month series to 735 when the true total was 638, so totals,
    averages and extremes are computed here and the prompt forbids arithmetic.
    """
    if not rows:
        return {}
    label_col = next((c for c in columns if not all(_is_num(r.get(c)) for r in rows)), None)
    if label_col is None and len(columns) > 1:
        label_col = columns[0]  # e.g. month/hour/year keys
    # Count series keyed by month/hour have no row for a zero period; find those first so
    # averages include them (11 rows for a 12-month year means one month had zero).
    missing_periods = 0
    zero_periods: dict[str, list[int]] = {}
    for key, full in (("month", range(1, 13)), ("hour", range(24))):
        if key in columns and all(_is_num(r.get(key)) for r in rows) and len(rows) < len(full):
            present = {int(r[key]) for r in rows}
            missing = [k for k in full if k not in present]
            if missing and len(rows) == len(present):
                zero_periods[f"{key}s_with_zero"] = missing
                missing_periods = len(missing)
    out: dict = {"rows": len(rows)}
    for c in columns:
        vals = [r.get(c) for r in rows]
        if c == label_col or not vals or not all(_is_num(v) for v in vals):
            continue
        hi = max(rows, key=lambda r: r[c])
        lo = min(rows, key=lambda r: r[c])
        periods = len(vals) + missing_periods
        out[c] = {"total": round(sum(vals), 2), "average": round(sum(vals) / periods, 2),
                  "max": hi[c], "min": 0 if missing_periods else lo[c]}
        if label_col:
            out[c]["max_at"] = hi.get(label_col)
            out[c]["min_at"] = zero_periods and next(iter(zero_periods.values())) or lo.get(label_col)
    out.update(zero_periods)
    return out


# ── ③ answer (streamed) ──────────────────────────────────────────────────────────────────


def _answer_input(state: State) -> str:
    plan, ctx, s = state["plan"], state["context"], settings()
    parts = [f"Question: {plan['standalone_question']}",
             (f"Intent: {plan['intent']}; data through {ctx['data_through']}; graph covers "
              f"{ctx['window_start']} onward, older years come from the SQL table (2006+).")]
    if state.get("places") or state.get("unresolved_places"):
        parts.append("Places:\n" + _places_text(state.get("places", []),
                                                state.get("unresolved_places", [])))
    if state.get("query"):
        parts.append(f"Query ({state.get('language')}):\n{state['query']}")
    if state.get("outcome") == "answered" and state.get("language"):
        rows = state.get("rows", [])
        shown = min(len(rows), s.llm_rows)
        parts.append(f"Results: {len(rows)} rows{' (truncated)' if state.get('truncated') else ''}"
                     f", first {shown} shown; columns {state.get('columns')}\n"
                     + json.dumps(rows[:shown], default=str))
        summary = summarize(state.get("columns", []), rows)
        if summary:
            parts.append("Exact summary computed over ALL rows of this result, and only these "
                         "rows (use it for totals, averages, highest/lowest; never calculate "
                         "them yourself):\n"
                         + json.dumps(summary, default=str))
    elif state.get("outcome") in ("no_valid_query", "query_error"):
        parts.append(f"No valid result: {state.get('error')}. Apologise briefly and suggest a "
                     "rephrasing; do not guess numbers.")
    if state.get("glossary"):
        parts.append("Relevant notes:\n" + "\n".join(f"- {g['text']}" for g in state["glossary"]))
    if state.get("profiles"):
        parts.append("Area profiles:\n" + "\n".join(f"- {p['text']}" for p in state["profiles"]))
    if plan["intent"] == "visit" and state.get("visit"):
        parts.append("Visit lookup:\n" + json.dumps(state["visit"], default=str))
        parts.append(prompts.VISIT_INSTRUCTIONS)
    if plan["intent"] == "off_topic":
        parts.append("This is outside what the assistant can answer: explain in one or two "
                     "sentences that it answers questions about reported crime in New York "
                     "City (2006 to the latest data) and crime forecasts. No chart.")
    if plan["intent"] == "greeting":
        parts.append("Reply briefly and say what kinds of questions you can answer. No chart.")
    return "\n\n".join(parts)


async def answer(state: State) -> dict:
    emit("status", {"step": "writing"})
    ctx, plan = state["context"], state["plan"]
    rows, columns = state.get("rows", []), state.get("columns", [])
    if rows:
        emit("table", {"columns": columns, "rows": rows, "truncated": state.get("truncated", False)})
    if state.get("query"):
        emit("query", {"language": state.get("language"), "text": state["query"],
                       "source": {"cypher": "graph", "sql": "sql", "forecast": "forecast"}
                       .get(state.get("language"), "")})
    system = prompts.ANSWER_SYSTEM.format(data_through=ctx["data_through"],
                                          data_year=str(ctx["data_through"])[:4],
                                          wants_chart=plan.get("wants_chart", "auto"))
    buf, sent = "", 0
    marker = prompts.META_MARKER
    async for token in llm.stream_text(llm.chat_model("low", temperature=0.2),
                                       [SystemMessage(system), HumanMessage(_answer_input(state))]):
        buf += token
        # stream everything before the marker; hold back a tail that could be its start
        cut = buf.find(marker)
        safe = cut if cut >= 0 else max(sent, len(buf) - len(marker))
        if safe > sent:
            emit("token", buf[sent:safe])
            sent = safe
    cut = buf.find(marker)
    text = re.sub(r"\n\s*(-{3,}|\*{3,}|_{3,})\s*$", "", (buf[:cut] if cut >= 0 else buf).strip())
    if cut < 0 and sent < len(buf):
        emit("token", buf[sent:])
    meta: dict = {}
    if cut >= 0:
        try:
            meta = json.loads(buf[cut + len(marker):].strip().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            meta = {}
    chart = None
    if plan.get("wants_chart") != "no" and state.get("outcome") == "answered":
        spec = meta.get("chart") if isinstance(meta, dict) else None
        if state.get("route") == "visit" and len(columns) > 1:
            # Always the hourly bars for that weekday: the point of a "when to go" answer.
            spec = {"mark": "bar", "x": "hour", "y": columns[1], "x_type": "ordinal",
                    "title": f"Reported crimes by hour on {columns[1].removeprefix('crimes_on_')}"}
        chart = build_chart(spec, columns, rows)
    if chart:
        emit("chart", chart)

    outcome = state.get("outcome") or ("off_topic" if plan["intent"] == "off_topic" else "answered")
    turn: Turn = {"question": state["message"], "standalone_question": plan["standalone_question"],
                  "route": state.get("route", ""), "language": state.get("language") or "",
                  "query": state.get("query") or "", "row_count": len(rows), "answer": text[:600]}
    turns = (state.get("turns", []) + [turn])[-settings().history_turns:]
    return {"answer": text, "chart": chart, "outcome": outcome,
            "turns": turns,
            # keep the checkpoint small: rows are not needed after the turn
            "rows": rows[:200]}


# ── graph ────────────────────────────────────────────────────────────────────────────────


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("route", route_node)
    g.add_node("graph_analyst", graph_analyst)
    g.add_node("sql_analyst", sql_analyst)
    g.add_node("forecast_analyst", forecast_analyst)
    g.add_node("visit_analyst", visit_analyst)
    g.add_node("knowledge", knowledge)
    g.add_node("answer", answer)
    g.add_edge(START, "plan")
    g.add_edge("plan", "route")
    g.add_conditional_edges("route", after_route)
    g.add_conditional_edges("graph_analyst", after_graph)
    for node in ("sql_analyst", "forecast_analyst", "visit_analyst", "knowledge"):
        g.add_edge(node, "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)
