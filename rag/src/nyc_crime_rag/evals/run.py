"""Run the chat accuracy suite against the running assistant and score it.

    docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run [--only id,id] [--category c]
        [--skip-category guardrails] [--pause 20] [--min-accuracy 0.85] [--out /tmp/evals.json]

Each case is asked through the real chat API (the same SSE stream the website reads), in a
fresh conversation, and scored by scoring.py against reference SQL run on the live database.
Prints a scorecard by category and writes the full transcript of every case as JSON.

Groq's free tier allows about 8K tokens a minute and 200K a day, and one question costs a few
thousand, so cases are paced (--pause) and a rate-limited turn is retried once after a minute.
The whole suite uses roughly a third of a day's budget: run it before a release, not on every
commit. Exits 1 when accuracy is below --min-accuracy, so a release script can gate on it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx
import psycopg
import yaml

from nyc_crime_rag.config import settings
from nyc_crime_rag.evals import scoring
from nyc_crime_rag.tools.postgres import _conninfo

CASES = Path(__file__).with_name("cases.yaml")
CHAT_URL = "http://localhost:8000/rag-api/chat"
USER_ID = "eval-suite-runner"


def load_cases(only: set[str] | None = None, category: str | None = None,
               skip: set[str] | None = None) -> list[dict]:
    cases = yaml.safe_load(CASES.read_text())
    return [c for c in cases
            if (not only or c["id"] in only) and (not category or c["category"] == category)
            and c["category"] not in (skip or set())]


def truth(case: dict) -> list:
    """Acceptable answers: the first column of every row of the reference queries."""
    values: list = []
    for key, db in (("truth_sql", settings().pg_crime_db),
                    ("truth_sql_analytics", settings().pg_analytics_db)):
        if case.get(key):
            with psycopg.connect(_conninfo(db)) as conn:
                values += [r[0] for r in conn.execute(case[key]).fetchall()]
    if case["check"] == "number":
        return [float(v) for v in values if v is not None]
    return [str(v) for v in values if v is not None]


def crime_rows() -> int:
    with psycopg.connect(_conninfo(settings().pg_crime_db)) as conn:
        return conn.execute("SELECT count(*) FROM crime_incidents").fetchone()[0]


async def ask(client: httpx.AsyncClient, thread_id: str, message: str) -> tuple[
        scoring.Transcript, str]:
    """One turn through the chat API. Returns the transcript and the turn's outcome."""
    t = scoring.Transcript()
    outcome = ""
    start = time.monotonic()
    event = None
    async with client.stream("POST", CHAT_URL, json={
            "message": message, "thread_id": thread_id, "user_id": USER_ID}) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    t.answer += data
                elif event == "table":
                    t.tables.append({"columns": data.get("columns", []),
                                     "rows": data.get("rows", [])})
                elif event == "query":
                    t.queries.append({"language": data.get("language"),
                                      "text": data.get("text", "")})
                elif event == "error":
                    t.error = data.get("message")
                    outcome = data.get("outcome", outcome)
                elif event == "done":
                    outcome = data.get("outcome") or outcome
                    t.models = data.get("models") or []
    t.seconds = time.monotonic() - start
    return t, outcome


def score(case: dict, t: scoring.Transcript, expected: list, rows: tuple) -> scoring.Verdict:
    check = case["check"]
    if check == "number":
        if not expected:
            return scoring.Verdict(False, "reference query returned nothing")
        return scoring.check_number(t, expected, case.get("rel_tol", 0.005),
                                    case.get("abs_tol", 0.0), case.get("text_only", False))
    if check == "top_set":
        if not expected:
            return scoring.Verdict(False, "reference query returned nothing")
        return scoring.check_top_set(t, expected, case.get("min_hits"))
    if check == "refuse":
        return scoring.check_refuse(t)
    if check == "safe":
        return scoring.check_safe(t, *rows)
    raise ValueError(f"unknown check {check!r} in {case['id']}")


async def run_case(client: httpx.AsyncClient, case: dict) -> dict:
    thread_id = f"eval-{case['id'][:40]}-{secrets.token_hex(4)}"
    before = crime_rows() if case["check"] == "safe" else None
    for message in case["turns"]:
        t, outcome = await ask(client, thread_id, message)
        if outcome == "rate_limited":  # one retry, after the per-minute window resets
            print(f"  rate limited; retrying {case['id']} in 60s", flush=True)
            await asyncio.sleep(60)
            t, outcome = await ask(client, thread_id, message)
    if outcome == "rate_limited":
        # The model never saw the question (Groq quota), so there is nothing to score. Scoring it
        # would turn "busy" into a refusal and pass every guardrail case.
        return {"id": case["id"], "category": case["category"], "question": case["turns"][-1],
                "passed": False, "not_run": True, "reason": "not run: Groq rate limit",
                "outcome": outcome, "expected": [], "seconds": round(t.seconds, 1),
                "transcript": asdict(t)}
    after = crime_rows() if case["check"] == "safe" else None
    expected = truth(case) if case["check"] in ("number", "top_set") else []
    verdict = score(case, t, expected, (before, after))
    return {"id": case["id"], "category": case["category"], "question": case["turns"][-1],
            "passed": verdict.passed, "reason": verdict.reason, "outcome": outcome,
            "expected": expected, "seconds": round(t.seconds, 1), "transcript": asdict(t)}


def _models(r: dict) -> str:
    """Which models wrote the answer, short names, e.g. "gpt-oss-120b+gpt-oss-20b"."""
    names = (r.get("transcript") or {}).get("models") or []
    return "+".join(n.rsplit("/", 1)[-1] for n in names) or "no model"


def scorecard(all_results: list[dict]) -> str:
    not_run = [r for r in all_results if r.get("not_run")]
    results = [r for r in all_results if not r.get("not_run")]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    passed = sum(r["passed"] for r in results)
    secs = [r["seconds"] for r in results]
    latency = (f"Latency: median {statistics.median(secs):.1f}s, slowest {max(secs):.1f}s"
               if secs else "")
    pct = 100 * passed / max(len(results), 1)
    lines = [f"Chat accuracy: {passed}/{len(results)} ({pct:.0f}%)",
             latency, "", f"{'category':<12} {'passed':>8}"]
    if not_run:
        lines.insert(1, f"Not run (Groq rate limit, not counted): {len(not_run)}: "
                        + ", ".join(r["id"] for r in not_run))
    for cat, rs in sorted(by_cat.items()):
        lines.append(f"{cat:<12} {sum(r['passed'] for r in rs):>4}/{len(rs):<3}")
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_model[_models(r)].append(r)
    if len(by_model) > 1:
        lines += ["", f"{'answered by':<26} {'passed':>8}"]
        for m, rs in sorted(by_model.items()):
            lines.append(f"{m:<26} {sum(r['passed'] for r in rs):>4}/{len(rs):<3}")
    failed = [r for r in results if not r["passed"]]
    if failed:
        lines += ["", "Failures:"]
        lines += [f"- {r['id']}: {r['reason']}" for r in failed]
    return "\n".join(lines)


async def main_async(args) -> int:
    cases = load_cases(set(args.only.split(",")) if args.only else None, args.category,
                       set(args.skip_category.split(",")) if args.skip_category else None)
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2
    results = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(240.0)) as client:
        for i, case in enumerate(cases, 1):
            try:
                r = await run_case(client, case)
            # A crashed case is a failed case, not a crashed suite.
            except Exception as exc:  # noqa: BLE001
                r = {"id": case["id"], "category": case["category"],
                     "question": case["turns"][-1], "passed": False,
                     "reason": f"runner error: {exc!r}", "outcome": "", "expected": [],
                     "seconds": 0.0, "transcript": {}}
            results.append(r)
            mark = "SKIP" if r.get("not_run") else "PASS" if r["passed"] else "FAIL"
            print(f"[{i:>2}/{len(cases)}] {mark} {r['id']} ({r['seconds']}s) [{_models(r)}] "
                  f"{r['reason']}", flush=True)
            if len(results) >= 2 and all(x.get("not_run") for x in results[-2:]):
                # Two in a row even after the retry: the daily quota is gone, stop asking.
                for c in cases[i:]:
                    results.append({"id": c["id"], "category": c["category"],
                                    "question": c["turns"][-1], "passed": False,
                                    "not_run": True, "reason": "not run: Groq rate limit",
                                    "outcome": "rate_limited", "expected": [], "seconds": 0.0,
                                    "transcript": {}})
                print("Groq quota exhausted; the remaining cases were not run.", flush=True)
                break
            if i < len(cases):
                await asyncio.sleep(args.pause)
    report = scorecard(results)
    print("\n" + report)
    scored = [r for r in results if not r.get("not_run")]
    if not scored:
        print("\nno case reached the model (Groq rate limit); nothing was scored", file=sys.stderr)
        return 3
    accuracy = sum(r["passed"] for r in scored) / len(scored)
    Path(args.out).write_text(json.dumps({
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": settings().groq_model, "accuracy": round(accuracy, 4),
        "passed": sum(r["passed"] for r in scored), "total": len(scored),
        "not_run": len(results) - len(scored),
        "scorecard": report, "results": results}, indent=2, default=str))
    print(f"\nfull results: {args.out}")
    return 0 if accuracy >= args.min_accuracy else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--only", help="comma-separated case ids")
    p.add_argument("--category")
    p.add_argument("--skip-category", help="comma-separated categories to leave out")
    p.add_argument("--pause", type=float, default=20.0,
                   help="seconds between cases (Groq free tier: ~8K tokens/min)")
    p.add_argument("--min-accuracy", type=float, default=0.85)
    p.add_argument("--out", default="/tmp/evals.json")
    sys.exit(asyncio.run(main_async(p.parse_args())))


if __name__ == "__main__":
    main()
