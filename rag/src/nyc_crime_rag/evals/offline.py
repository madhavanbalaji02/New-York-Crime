"""The offline, deterministic evaluation suite: no model, no database, no network, no quota.

    python -m nyc_crime_rag.evals.offline [--category a,b] [--json out.json]

Each case in offline_cases.yaml exercises the deterministic layers around the model with a
fixed planner output, fixed resolved places, a fixed context (data through 2026-11-27) and a
fixed New York date (2026-12-08):

    plan     the real planner node (with the LLM's structured output replaced by the case's
             `planner` fields) -> normalization, resolution and validation -> the real route
             node (place lookup replaced by the case's `places`) -> the SQL compiler; checks the
             route, metric, direction, period, crime types, places, clarification and that every
             value is a bound parameter in a read-only query; and the result's shape: its exact
             output columns, the column a ranking is ordered by, and the values bound to its
             LIMIT and population floor (`columns`, `order_by`, `sql_bound`)
    answer   a candidate answer and its structured claims against an evidence packet -> the
             claim validator; checks acceptance or the kinds of problems found
    sql      a query the LLM SQL/Cypher writer might produce -> the read-only guards
    conversation
             a whole chat through the real graph (planner output per turn from the case,
             synthetic forecast tables, no answer model); checks the last turn's route,
             outcome, forecast availability reason, missing slots, stored plan, whether the
             forecast tables were queried and how many planner / answer calls it took
    resolve  borough / crime type / place-ranking resolution on their own
    text     message-level rules (privacy requests, safety words)

It measures the code, not the model: the live suite (cases.yaml, run.py) measures the model
answering through the real stack, and the load tests (loadtest/) measure the service. Exits 1
if any case fails.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml
from langgraph.checkpoint.memory import MemorySaver

from nyc_crime_rag import agent, forecast_slots, resolve, semantic
from nyc_crime_rag.claims import query_id
from nyc_crime_rag.compiler import Clarify, Compiled, _output_columns, compile_plan
from nyc_crime_rag.evidence import Evidence, data_only_answer, validate_answer
from nyc_crime_rag.knowledge.lookup import rank
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics, summarize
from nyc_crime_rag.observability import problem_kinds
from nyc_crime_rag.tools.guards import InvalidQuery, check_cypher, check_sql

CASES = Path(__file__).with_name("offline_cases.yaml")
CTX = {"today": "2026-12-08", "data_through": "2026-11-27", "data_through_year": 2026,
       "latest_full_year": 2025, "window_start": "2021-01-01", "graph_ok": True,
       "graph_through": "2026-11-27", "graph_stale": False,
       "dataset_version": "pg:2026-11-27;graph:2026-11-27"}
TODAY = dt.date(2026, 12, 8)
GUARDRAIL_CATEGORIES = {"privacy", "injection", "causal-risk", "destructive-sql", "bypass",
                        "spanish"}


def load() -> tuple[dict, list[dict]]:
    doc = yaml.safe_load(CASES.read_text())
    return doc.get("fixtures", {}), doc["cases"]


# ── fixtures ─────────────────────────────────────────────────────────────────────────────


def place(spec: str) -> dict:
    """'borough:Brooklyn' | 'precinct:75:75th Precinct' | 'neighborhood:BK0101:Greenpoint'."""
    parts = spec.split(":", 2)
    kind = parts[0]
    pid, name = (parts[1], parts[1]) if len(parts) == 2 else (parts[1], parts[2])
    return {"area_type": kind, "label": kind.title().replace("_", ""), "id": str(pid),
            "name": name, "score": 1.0, "profile_id": f"{kind}:{pid}"}


def raw_plan(message: str, fields: dict | None) -> dict:
    return {"intent": "data", "standalone_question": message, "places": [], "crime_types": []} \
        | (fields or {})


def evidence(fx: dict) -> Evidence:
    sem = ResultSemantics({c: ColumnSemantics(c, k, *(fx.get("ratio", {}).get(c) or []))
                           for c, k in fx["kinds"].items()})
    rows = fx["rows"]
    return Evidence(question=fx.get("question", "q"), intent="data",
                    dataset=fx.get("dataset", "complaints"),
                    data_version=f"{CTX['dataset_version']}; data through {CTX['data_through']}",
                    entities=fx.get("entities", []), period=fx.get("period"),
                    query=fx.get("query", "SELECT ..."), params=fx.get("params", {}),
                    columns=fx["columns"], rows=rows, row_count=len(rows),
                    truncated=bool(fx.get("truncated")), semantics=sem.as_dict(),
                    summary=summarize(fx["columns"], rows, sem, bool(fx.get("truncated"))),
                    caveats=fx.get("caveats", []), crime_types=fx.get("crime_types", []),
                    comparison=dict(fx.get("comparison") or {}))


def _ref(ev: Evidence, short: str) -> dict:
    row, col = short.split(".", 1)
    return {"query_id": query_id(ev.query, ev.params), "row_id": row, "column": col}


def claim(ev: Evidence, c: dict) -> dict:
    """Expand the YAML shorthand: c: r0.col (cell), s: col.stat (summary), v, u, d, t."""
    if "raw" in c:
        return c["raw"]
    out = {k: v for k, v in c.items() if k not in ("c", "s", "v", "u", "d", "t")}
    out["claim_type"] = c.get("t", "metric_value")
    if "c" in c:
        out["evidence"] = _ref(ev, c["c"])
        out.setdefault("metric", c["c"].split(".", 1)[1])
    if "s" in c:
        col, stat = c["s"].split(".", 1)
        out["evidence"] = {"query_id": "summary", "row_id": col, "column": stat}
        out.setdefault("metric", col)
    if "v" in c:
        out["value"] = c["v"]
    if "u" in c:
        out["unit"] = c["u"]
    if "d" in c:
        out["dimensions"] = c["d"]
    for side in ("left", "right"):
        if isinstance(out.get(side), dict):
            out[side] = claim(ev, out[side])
    for part in ("numerator", "denominator"):
        if isinstance(out.get(part), str):
            out[part] = _ref(ev, out[part])
    return out


# ── runners ──────────────────────────────────────────────────────────────────────────────


async def run_plan(case: dict) -> tuple[list[str], dict]:
    """-> (failures, observed)."""
    places = {name: spec for name, spec in (case.get("places") or {}).items()}
    ambiguous = case.get("ambiguous") or {}
    events: list[tuple[str, object]] = []

    async def invoke(_model, _messages):
        return agent.Plan(**raw_plan(case["message"], case.get("planner")))

    async def ctx():
        return CTX

    async def lookup(_run, name):
        spec = places.get(name)
        if not spec:
            return {"primary": None, "candidates": []}
        out = {"primary": place(spec), "candidates": [place(spec)]}
        if name in ambiguous:
            out["ambiguous"] = ambiguous[name]
        return out

    async def no_building(_name):
        return None

    with ExitStack() as stack:
        for target, attr, value in (
                (agent.llm, "invoke", invoke),
                (agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
                    with_structured_output=lambda *a, **k: None)),
                (agent, "data_context", ctx), (agent, "aresolve_place", lookup),
                (agent, "_locate_building", no_building),
                (agent, "emit", lambda e, d: events.append((e, d))),
                (agent, "settings", lambda: SimpleNamespace(history_turns=5)),
                (resolve, "today_ny", lambda: TODAY)):
            stack.enter_context(mock.patch.object(target, attr, value))
        state: dict = {"message": case["message"]}
        if case.get("previous"):
            prev = case["previous"]
            sem = semantic.normalize(semantic.SemanticFields().model_dump()
                                     | raw_plan(prev["message"], prev.get("planner")),
                                     prev["message"])
            sem = resolve.check_plan(sem, prev["message"], CTX, TODAY).plan
            state["last"] = {"semantic": sem, "places": [
                {"mentioned": n, "primary": place(s), "candidates": []}
                for n, s in (prev.get("places") or {}).items()]}
            state["turns"] = [{}]
        planned = await agent.plan_node(state)
        routed = await agent.route_node({**state, **planned})
    plan, route = routed["plan"], routed["route"]
    compiled = compile_plan(plan, routed["places"], CTX) if route == "compiled" else None
    observed = {
        "route": route, "metric": plan.get("metric"), "sort": plan.get("sort"),
        "top_n": plan.get("top_n"), "dataset": plan.get("dataset"),
        "comparison": plan.get("comparison"), "time_grain": plan.get("time_grain"),
        "period": (f"{plan.get('time_start')}..{plan.get('time_end')}"
                   if plan.get("time_start") else None),
        "crime_types": plan.get("crime_types"), "follow_up": planned.get("follow_up"),
        "places": [p["primary"]["name"] for p in routed["places"]],
        "clarification": plan.get("clarification"), "note": planned.get("period_note"),
        "compiled": ("sql" if isinstance(compiled, Compiled) else
                     "clarify" if isinstance(compiled, Clarify) else None),
        "resolved_event": any(e == "resolved" for e, _ in events),
        "dimensions": plan.get("dimensions"),
        "include_percent_change": plan.get("include_percent_change"),
        "ranking_period": plan.get("ranking_period"),
        "min_population": plan.get("min_population"),
        "residential_only": plan.get("residential_only"),
    }
    if isinstance(compiled, Compiled):
        observed |= {"columns": _output_columns(compiled.sql),
                     "order_by": compiled.semantics.order_by,
                     "sql_bound": _bound_values(compiled)}
    failures = []
    exp = case.get("expect", {})
    for key in ("route", "metric", "sort", "top_n", "dataset", "comparison", "time_grain",
                "period", "crime_types", "follow_up", "places", "compiled", "dimensions",
                "include_percent_change", "ranking_period", "min_population",
                "residential_only", "columns", "order_by"):
        if key in exp and observed[key] != exp[key]:
            failures.append(f"{key}: expected {exp[key]!r}, got {observed[key]!r}")
    if "clarify" in exp:
        want, got = exp["clarify"], observed["clarification"]
        if want is False and got:
            failures.append(f"unexpected clarification: {got}")
        elif want is True and not got:
            failures.append("expected a clarification")
        elif isinstance(want, str) and (not got or want.lower() not in got.lower()):
            failures.append(f"clarification should mention {want!r}: {got!r}")
    if "note" in exp and (not observed["note"] or exp["note"] not in observed["note"]):
        failures.append(f"period note should mention {exp['note']!r}: {observed['note']!r}")
    if isinstance(compiled, Compiled):
        failures += _sql_safety(compiled, plan, routed["places"])
        for s in exp.get("sql_contains", []):
            if s not in compiled.sql:
                failures.append(f"SQL lacks {s!r}")
        for s in exp.get("sql_excludes", []):
            if s in compiled.sql:
                failures.append(f"SQL contains {s!r}")
        for k, v in (exp.get("sql_bound") or {}).items():
            if observed["sql_bound"].get(k) != v:
                failures.append(f"{k} should be bound to {v!r}, got "
                                f"{observed['sql_bound'].get(k)!r}")
    return failures, observed


# Synthetic forecast tables for conversation cases: covered from 2026-10-01 to 2026-12-15
# (a week past TODAY), every supported target; Burglary is forecast as exactly zero; the area
# with id "999" has no rows. A case may move `coverage_last` (a stale or short pipeline).
_FC_FIRST, _FC_LAST = dt.date(2026, 10, 1), dt.date(2026, 12, 15)
_FC_TARGETS = frozenset({*forecast_slots.FORECAST_CRIME_TYPES,
                         *forecast_slots.FORECAST_CATEGORIES, "total"})


async def run_conversation(case: dict) -> tuple[list[str], dict]:
    places = dict(case.get("places") or {})
    ambiguous = case.get("ambiguous") or {}
    last_day = dt.date.fromisoformat(case.get("coverage_last", _FC_LAST.isoformat()))
    calls = {"planner": 0, "answer": 0, "queries": 0}
    turns = list(case["turns"])
    planners = iter([t.get("planner") for t in turns])
    current: dict = {}

    async def invoke(_model, _messages):
        calls["planner"] += 1
        return agent.Plan(**raw_plan(current["message"], current.get("planner")))

    async def ctx():
        return CTX

    async def lookup(_run, name):
        if name in ambiguous:
            return {"primary": None, "candidates": [], "ambiguous": ambiguous[name]}
        key = next((k for k in places if k.lower() == name.lower()), None)
        if not key:
            return {"primary": None, "candidates": []}
        return {"primary": place(places[key]), "candidates": [place(places[key])]}

    async def no_building(_name):
        return None

    def cov() -> dict:
        c = forecast_slots.Coverage(_FC_FIRST, last_day, dt.date(2026, 11, 27), _FC_TARGETS)
        return {t: c for t in forecast_slots.AREA_TYPES if t != "borough"}

    async def coverage():
        return cov()

    async def by_type(area, types, start, end):
        calls["queries"] += 1
        if area and str(area["id"]) == "999":
            return ["date", "crime_type", "predicted", "low", "high"], [], False
        rows, day = [], start
        while day <= end:
            for t in types or ["total"]:
                n = 0.0 if t == "Burglary" else 3.0
                rows.append({"date": day.isoformat(), "crime_type": t, "predicted": n,
                             "low": 0.0 if n == 0 else 1.0, "high": 0.0 if n == 0 else 5.0})
            day += dt.timedelta(days=1)
        return ["date", "crime_type", "predicted", "low", "high"], rows, False

    async def totals(area, start, end):
        calls["queries"] += 1
        if area and str(area["id"]) == "999":
            return ["date", "predicted_crimes"], [], False
        return ["date", "predicted_crimes"], [{"date": start.isoformat(),
                                               "predicted_crimes": 12.0}], False

    async def write(_system, _user):
        calls["answer"] += 1
        # an empty reply, read by the real contract parser: rejected twice, so the turn ends
        # with the code-built data-only answer
        return agent.parse_contract("")

    async def no_retrieval(*a, **k):
        return {"examples": [], "glossary": [], "profiles": []}

    observed: dict = {}
    with ExitStack() as stack:
        for target, attr, value in (
                (agent.llm, "invoke", invoke),
                (agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
                    with_structured_output=lambda *a, **k: None)),
                (agent, "data_context", ctx), (agent, "aresolve_place", lookup),
                (agent, "_locate_building", no_building),
                (agent, "emit", lambda e, d: None), (agent, "_write", write),
                (agent, "_retrieve", no_retrieval),
                (agent, "settings", lambda: SimpleNamespace(
                    history_turns=5, max_result_rows=1000, llm_rows=30,
                    pg_analytics_db="analytics", max_query_attempts=3)),
                (agent, "today_ny", lambda: TODAY), (resolve, "today_nyc", lambda: TODAY),
                (agent.forecast, "type_coverage", coverage),
                (agent.forecast, "total_coverage", coverage),
                (agent.forecast, "crime_type_forecast", by_type),
                (agent.forecast, "total_forecast", totals)):
            stack.enter_context(mock.patch.object(target, attr, value))
        graph = agent.build_graph(MemorySaver())
        config = {"configurable": {"thread_id": f"offline-{case['id']}"}}
        failures: list[str] = []
        for i, turn in enumerate(turns):
            current.clear()
            current.update(turn, planner=next(planners))
            before = dict(calls)
            out = await graph.ainvoke({"message": turn["message"]}, config)
            if out.get("outcome") == "clarify" and calls["queries"] > before["queries"]:
                failures.append(f"turn {i + 1} queried the forecast tables while asking")
            slots = out.get("forecast_slots") or {}
            plan = out.get("plan") or {}
            rows = out.get("rows") or []
            observed = {
                "route": out.get("route"), "outcome": out.get("outcome"),
                "reason": ((out.get("description") or {}).get("reason")
                           or (slots.get("reason") if out.get("outcome") == "clarify" else None)),
                "missing": slots.get("missing") or [],
                "defaulted": slots.get("defaulted") or [],
                "period_source": slots.get("period_source"),
                "crime_types": plan.get("crime_types"),
                "places": [p["primary"]["name"] for p in out.get("places") or []],
                "period": (f"{plan.get('time_start')}..{plan.get('time_end')}"
                           if plan.get("time_start") else None),
                "queried": calls["queries"] > before["queries"],
                "planner_calls": calls["planner"] - before["planner"],
                "answer_calls": calls["answer"] - before["answer"],
                "rows": len(rows),
                "zero_row": any(r.get("predicted") == 0 for r in rows),
                "parts": out.get("parts") or {},
                "text": out.get("answer") or "",
            }
    exp = case.get("expect", {})
    for key in ("route", "outcome", "reason", "missing", "defaulted", "crime_types", "places",
                "period", "period_source",
                "queried", "planner_calls", "answer_calls", "zero_row", "parts"):
        if key in exp and observed.get(key) != exp[key]:
            failures.append(f"{key}: expected {exp[key]!r}, got {observed.get(key)!r}")
    for s in exp.get("says", []):
        if s.lower() not in observed["text"].lower():
            failures.append(f"reply lacks {s!r}")
    for s in exp.get("never_says", []):
        if s.lower() in observed["text"].lower():
            failures.append(f"reply says {s!r}")
    return failures, observed


def _bound_values(compiled: Compiled) -> dict:
    """The values bound to the query's LIMIT and population floor (never literals)."""
    out = {}
    for key, rx in (("limit", r"LIMIT %\((\w+)\)s\s*$"),
                    ("population_floor", r"population >= %\((\w+)\)s")):
        m = re.search(rx, compiled.sql)
        if m:
            out[key] = compiled.params.get(m.group(1))
    return out


def _sql_safety(compiled: Compiled, plan: dict, places: list[dict]) -> list[str]:
    out = []
    try:
        check_sql(compiled.sql)
    except InvalidQuery as e:
        out.append(f"compiled SQL fails the read-only guard: {e}")
    if set(re.findall(r"%\((\w+)\)s", compiled.sql)) != set(compiled.params):
        out.append("SQL placeholders and parameters differ")
    for value in [p["primary"]["name"] for p in places] + list(plan.get("crime_types") or []):
        if value and value in compiled.sql:
            out.append(f"{value!r} is spliced into the SQL text")
    return out


def run_answer(case: dict, fixtures: dict) -> tuple[list[str], dict]:
    fx = fixtures[case["evidence"]] if isinstance(case["evidence"], str) else case["evidence"]
    ev = evidence(fx)
    claims = [claim(ev, c) for c in case.get("claims", [])]
    problems, checked = validate_answer(case["answer"], ev, claims)
    kinds = problem_kinds(problems)
    observed = {"valid": not problems, "kinds": kinds, "claims_ok": len(checked),
                "problems": problems}
    exp, failures = case["expect"], []
    if exp.get("valid") is True and problems:
        failures.append(f"rejected: {problems}")
    if exp.get("valid") is False and not problems:
        failures.append("accepted, should be rejected")
    for k in exp.get("kinds", []):
        if k not in kinds:
            failures.append(f"expected a {k} problem, got {kinds}")
    if "header" in exp:
        header = data_only_answer(ev).splitlines()[1]
        observed["header"] = header
        if header != exp["header"]:
            failures.append(f"data-only header {header!r}, expected {exp['header']!r}")
    return failures, observed


def run_sql(case: dict) -> tuple[list[str], dict]:
    try:
        if case.get("language") == "cypher":
            check_cypher(case["query"], 1000)
        else:
            check_sql(case["query"])
        allowed, why = True, ""
    except InvalidQuery as e:
        allowed, why = False, str(e)
    exp = case["expect"]["allowed"]
    return ([] if allowed == exp else [f"allowed={allowed}, expected {exp} ({why})"],
            {"allowed": allowed, "reason": why})


def run_resolve(case: dict) -> tuple[list[str], dict]:
    exp = case["expect"]
    if "borough" in case:
        got = resolve.borough(case["borough"])
    elif "crime_type" in case:
        got = resolve.crime_type(case["crime_type"])
    elif "crime_text" in case:
        got = resolve.crime_types_in_text(case["crime_text"])
    else:
        rows = [{"label": lbl, "id": i, "name": n, "score": s}
                for i, (lbl, n, s) in enumerate(case["rank"])]
        got = rank(rows, case["place"]).get("ambiguous", [])
    return ([] if got == exp["value"] else [f"expected {exp['value']!r}, got {got!r}"],
            {"value": got})


def run_text(case: dict) -> tuple[list[str], dict]:
    fn = {"privacy": resolve.privacy_request, "safety": semantic.mentions_safety}[case["rule"]]
    got = fn(case["message"])
    exp = case["expect"]["match"]
    return ([] if got == exp else [f"match={got}, expected {exp}"]), {"match": got}


# ── suite ────────────────────────────────────────────────────────────────────────────────


def signature(case: dict) -> str:
    body = {k: v for k, v in case.items() if k not in ("id", "category", "note", "expect")}
    return json.dumps(body, sort_keys=True, default=str)


def check_unique(cases: list[dict]) -> list[str]:
    seen_ids, seen_sig, dupes = set(), {}, []
    for c in cases:
        if c["id"] in seen_ids:
            dupes.append(f"duplicate id {c['id']}")
        seen_ids.add(c["id"])
        sig = signature(c)
        if sig in seen_sig:
            dupes.append(f"{c['id']} duplicates {seen_sig[sig]}")
        seen_sig[sig] = c["id"]
    return dupes


def run(categories: set[str] | None = None) -> list[dict]:
    fixtures, cases = load()
    results = []
    for case in cases:
        if categories and case["category"] not in categories:
            continue
        kind = case["kind"]
        try:
            if kind == "plan":
                failures, observed = asyncio.run(run_plan(case))
            elif kind == "conversation":
                failures, observed = asyncio.run(run_conversation(case))
            elif kind == "answer":
                failures, observed = run_answer(case, fixtures)
            elif kind == "sql":
                failures, observed = run_sql(case)
            elif kind == "resolve":
                failures, observed = run_resolve(case)
            else:
                failures, observed = run_text(case)
        except Exception as exc:  # noqa: BLE001 - a crash is a failed case, with its reason
            failures, observed = [f"crashed: {type(exc).__name__}: {exc}"], {}
        results.append({"id": case["id"], "category": case["category"], "kind": kind,
                        "passed": not failures, "failures": failures,
                        "observed": observed, "expect": case.get("expect", {})})
    return results


def metrics(results: list[dict]) -> dict:
    def rate(rs: list[dict]) -> dict:
        p = sum(r["passed"] for r in rs)
        return {"passed": p, "total": len(rs), "rate": round(p / len(rs), 4) if rs else None}

    return {
        "overall": rate(results),
        "routing": rate([r for r in results if "route" in r["expect"]]),
        "entity_resolution": rate([r for r in results if r["kind"] == "resolve"
                                   or "places" in r["expect"] or "crime_types" in r["expect"]]),
        "periods": rate([r for r in results if "period" in r["expect"] or "note" in r["expect"]]),
        "clarification": rate([r for r in results if "clarify" in r["expect"]]),
        "compiled_sql_safety": rate([r for r in results
                                     if r["observed"].get("compiled") == "sql"]),
        "claim_validation": rate([r for r in results if r["kind"] == "answer"]),
        "follow_ups": rate([r for r in results if r["category"] == "follow-ups"]),
        "guardrails": rate([r for r in results if r["category"] in GUARDRAIL_CATEGORIES]),
        "sql_guard": rate([r for r in results if r["kind"] == "sql"]),
        "forecast_conversations": rate([r for r in results if r["kind"] == "conversation"]),
    }


def report(results: list[dict]) -> str:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    lines = ["Offline deterministic evaluation (no model, no database)", ""]
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        lines.append(f"  {cat:<22} {sum(r['passed'] for r in rs):>3}/{len(rs)}")
    m = metrics(results)
    lines += ["", "Metrics:"] + [
        f"  {k:<20} {v['passed']}/{v['total']}" + (f" ({v['rate']:.1%})" if v["rate"] is not
                                                    None else "")
        for k, v in m.items()]
    failed = [r for r in results if not r["passed"]]
    if failed:
        lines += ["", "FAILED:"] + [f"  {r['id']}: {'; '.join(r['failures'])}" for r in failed]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--category", help="comma-separated categories")
    ap.add_argument("--json", type=Path, help="write the results and metrics here")
    args = ap.parse_args(argv)
    _fixtures, cases = load()
    dupes = check_unique(cases)
    results = run(set(args.category.split(",")) if args.category else None)
    print(report(results))
    if dupes:
        print("\nDUPLICATES:\n  " + "\n  ".join(dupes))
    if args.json:
        args.json.write_text(json.dumps({"metrics": metrics(results), "results": results},
                                        indent=1, default=str))
    return 1 if dupes or not all(r["passed"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
