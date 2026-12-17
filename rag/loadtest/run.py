"""Conservative local load and failure scenarios against the chat API.

    # terminal 1: the harness (fake model and databases, real API code path)
    cd rag && uv run uvicorn loadtest.harness:app --host 127.0.0.1 --port 8765 \
        --timeout-graceful-shutdown 20
    # terminal 2
    cd rag && uv run python -m loadtest.run --base http://127.0.0.1:8765 --json out.json

Refuses non-local targets unless --allow-remote is given: never point it at the public site
or anything that calls the paid model API. Reports only what it measured; the targets it
prints are the goals from loadtest/README.md, not results.

Scenarios (each runs alone, one after another):
  health            GET /health/live and /health/ready, 400 requests, 20 concurrent
  conversations     20 new conversations asking at once (more than active + waiting slots)
  steady            4 concurrent clients, 3 questions each in their own conversation
  same_thread       3 questions sent at once in one conversation (per-conversation limit)
  cache             the same opening question in 30 new conversations, sequentially
  overload          40 questions at once: expect 503 + Retry-After past the queue
  disconnect        10 clients hang up after the first event; turns must still finish
  failures          slow model, model 429, model timeout, DB timeout: one each
  leakage           20 conversations, 2 questions each, answers checked for other threads
  readiness         dependency failure -> /health/ready 503, recovery -> 200
  shutdown          (--shutdown only) SIGTERM with turns in flight: all finish within grace
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time
import uuid
from urllib.parse import urlparse

import httpx

PREFIX = "/rag-api"
# Stamped on every report: these numbers are never production measurements.
MEASUREMENT = {
    "kind": "local-fake-model",
    "note": ("Local measurement against loadtest/harness.py: the real chat API code path with a "
             "FAKE model and in-memory fakes for the databases and cache, on a developer "
             "laptop. Not production latency, not the deployed host, not real model behaviour."),
}
TARGETS = {
    "health_p95_ms": 250,
    "cached_answer_start_p95_ms": 2000,
    "cross_conversation_leaks": 0,
    "lost_turns": 0,
    "shutdown_within_grace_s": 20,
}


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


def summary(ms: list[float]) -> dict:
    return {"n": len(ms), "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95), "p99_ms": pct(ms, 99),
            "max_ms": round(max(ms), 1) if ms else None}


def tid() -> str:
    return "loadtest-" + uuid.uuid4().hex[:16]


async def ps(*args: str) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec("ps", *args, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL)
    out, _ = await proc.communicate()
    return proc.returncode, out.decode()


class Sampler:
    """RSS and CPU of the server process, sampled with ps while a scenario runs."""

    def __init__(self, pid: int | None):
        self.pid, self.rss, self.cpu, self._task = pid, [], [], None

    async def _loop(self):
        while True:
            try:
                out = (await ps("-o", "rss=,%cpu=", "-p", str(self.pid)))[1].split()
                if len(out) == 2:
                    self.rss.append(int(out[0]) / 1024)
                    self.cpu.append(float(out[1]))
            except OSError:
                pass
            await asyncio.sleep(0.25)

    def __enter__(self):
        if self.pid:
            self._task = asyncio.get_running_loop().create_task(self._loop())
        return self

    def __exit__(self, *exc):
        if self._task:
            self._task.cancel()

    def result(self) -> dict:
        if not self.rss:
            return {}
        return {"rss_mb_start": round(self.rss[0], 1), "rss_mb_max": round(max(self.rss), 1),
                "rss_mb_end": round(self.rss[-1], 1), "cpu_pct_max": max(self.cpu)}


async def ask(client: httpx.AsyncClient, message: str, thread: str,
              hang_up_after: int | None = None) -> dict:
    """One question. Returns status, Retry-After, events, first-event/first-token/total ms."""
    t0 = time.perf_counter()
    r: dict = {"status": None, "events": [], "text": "", "first_event_ms": None,
               "first_token_ms": None, "total_ms": None, "retry_after": None, "done": None,
               "error": None}
    try:
        async with client.stream("POST", f"{PREFIX}/chat",
                                 json={"message": message, "thread_id": thread}) as resp:
            r["status"] = resp.status_code
            r["retry_after"] = resp.headers.get("retry-after")
            if resp.status_code != 200:
                await resp.aread()
                r["total_ms"] = (time.perf_counter() - t0) * 1000
                return r
            event = None
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: ") and event:
                    now = (time.perf_counter() - t0) * 1000
                    data = json.loads(line[6:])
                    r["events"].append(event)
                    if r["first_event_ms"] is None:
                        r["first_event_ms"] = now
                    if event == "token":
                        r["first_token_ms"] = r["first_token_ms"] or now
                        r["text"] += data
                    elif event == "done":
                        r["done"] = data
                    elif event == "error":
                        r["error"] = data
                    if hang_up_after and len(r["events"]) >= hang_up_after:
                        break
    except httpx.HTTPError as exc:
        r["error"] = {"transport": type(exc).__name__}
    r["total_ms"] = (time.perf_counter() - t0) * 1000
    return r


async def stats(client) -> dict:
    return (await client.get("/loadtest/stats")).json()


async def settle(client, timeout: float = 30) -> dict:
    """Wait for every turn to finish and every stream to close (bounded)."""
    end = time.monotonic() + timeout
    while True:
        s = await stats(client)
        if (s["tasks"] == 0 and s["open_streams"] == 0) or time.monotonic() > end:
            return s
        await asyncio.sleep(0.2)


def outcomes(results: list[dict]) -> dict:
    out: dict = {}
    for r in results:
        key = (str(r["status"]) if r["status"] != 200
               else (r["done"] or {}).get("outcome") or (r["error"] or {}).get("outcome")
               or "no_done_event")
        out[key] = out.get(key, 0) + 1
    return out


# ── scenarios ───────────────────────────────────────────────────────────────────────────


async def health(client):
    ms: dict[str, list[float]] = {"live": [], "ready": []}
    errors = 0
    sem = asyncio.Semaphore(20)

    async def one(path, key):
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            resp = await client.get(f"{PREFIX}/health/{path}")
            ms[key].append((time.perf_counter() - t0) * 1000)
            errors += resp.status_code != 200

    t0 = time.perf_counter()
    await asyncio.gather(*(one(p, p) for p in ("live", "ready") for _ in range(200)))
    secs = time.perf_counter() - t0
    return {"requests": 400, "concurrency": 20, "errors": errors,
            "throughput_rps": round(400 / secs, 1),
            "live": summary(ms["live"]), "ready": summary(ms["ready"])}


async def conversations(client, n=20):
    t0 = time.perf_counter()
    rs = await asyncio.gather(*(ask(client, f"How many robberies in 2024? #{i}", tid())
                                for i in range(n)))
    secs = time.perf_counter() - t0
    ok = [r for r in rs if (r["done"] or {}).get("outcome") == "answered"]
    return {"questions": n, "outcomes": outcomes(rs), "wall_s": round(secs, 2),
            "answered_per_s": round(len(ok) / secs, 2),
            "first_event": summary([r["first_event_ms"] for r in ok]),
            "first_token": summary([r["first_token_ms"] for r in ok]),
            "total": summary([r["total_ms"] for r in ok]),
            "retry_after_on_refusals": sorted({r["retry_after"] for r in rs
                                              if r["status"] in (429, 503)})}


async def steady(client, clients=4, per_client=3):
    async def user(i):
        thread, out = tid(), []
        for j in range(per_client):
            out.append(await ask(client, f"Question {j} from client {i} [steady]", thread))
        return out

    t0 = time.perf_counter()
    rs = [r for group in await asyncio.gather(*(user(i) for i in range(clients))) for r in group]
    secs = time.perf_counter() - t0
    ok = [r for r in rs if (r["done"] or {}).get("outcome") == "answered"]
    return {"clients": clients, "questions": len(rs), "outcomes": outcomes(rs),
            "answered_per_s": round(len(ok) / secs, 2),
            "first_token": summary([r["first_token_ms"] for r in ok]),
            "total": summary([r["total_ms"] for r in ok])}


async def same_thread(client):
    thread = tid()
    rs = await asyncio.gather(*(ask(client, f"Same conversation question {i}", thread)
                                for i in range(3)))
    return {"sent_at_once": 3, "outcomes": outcomes(rs),
            "retry_after": [r["retry_after"] for r in rs if r["status"] == 429]}


async def cache(client, n=30):
    q = f"How many burglaries in Queens in 2023? {uuid.uuid4().hex[:6]}"
    before = await stats(client)
    rs = [await ask(client, q, tid()) for _ in range(n)]
    after = await stats(client)
    hits = after["cache_hits"] - before.get("cache_hits", 0)
    cached = [r for r in rs[1:] if r["done"] and r["done"].get("models") == ["cache"]]
    return {"questions": n, "outcomes": outcomes(rs), "cache_hits": hits,
            "cache_hit_rate": round(hits / n, 3),
            "miss_first_token": summary([rs[0]["first_token_ms"]]),
            "cached_answer_start": summary([r["first_token_ms"] for r in cached]),
            "cached_total": summary([r["total_ms"] for r in cached])}


async def overload(client, n=40):
    t0 = time.perf_counter()
    rs = await asyncio.gather(*(ask(client, f"Overload question {i}", tid()) for i in range(n)))
    refused = [r for r in rs if r["status"] in (429, 503)]
    in_stream_busy = [r for r in rs if (r["error"] or {}).get("outcome") == "busy"]
    return {"questions": n, "outcomes": outcomes(rs),
            "wall_s": round(time.perf_counter() - t0, 2),
            "refused_with_retry_after": sum(1 for r in refused if r["retry_after"]),
            "refused_without_retry_after": sum(1 for r in refused if not r["retry_after"]),
            "refusal_latency": summary([r["total_ms"] for r in refused]),
            "busy_after_queue_wait": len(in_stream_busy)}


async def disconnect(client, n=10):
    before = await stats(client)
    rs = await asyncio.gather(*(ask(client, f"Hang up early {i}", tid(), hang_up_after=1)
                                for i in range(n)))
    after = await settle(client)
    return {"clients_hung_up": n, "accepted": sum(r["status"] == 200 for r in rs),
            "turns_finished_after_hangup": after["turns_finished"] - before["turns_finished"],
            "open_streams_after": after["open_streams"], "tasks_after": after["tasks"]}


async def failures(client):
    out = {}
    for name, marker in (("slow_model", "[slow]"), ("model_429", "[429]"),
                         ("model_timeout", "[model-timeout]"), ("db_timeout", "[db-timeout]")):
        r = await ask(client, f"Failure case {marker}", tid())
        out[name] = {"status": r["status"], "total_ms": round(r["total_ms"], 1),
                     "outcome": (r["done"] or {}).get("outcome"),
                     "error_event": (r["error"] or {}).get("outcome"),
                     "retry_after": (r["error"] or {}).get("retry_after"),
                     "stream_ended_with_done": r["done"] is not None}
    return out


async def leakage(client, n=20):
    threads = [tid() for _ in range(n)]
    firsts = [f"First question {uuid.uuid4().hex[:10]}" for _ in range(n)]
    sem = asyncio.Semaphore(4)  # within the active slots: this checks isolation, not capacity

    async def bounded(message, thread):
        async with sem:
            return await ask(client, message, thread)

    firsts_r = await asyncio.gather(*(bounded(q, t) for q, t in zip(firsts, threads,
                                                                    strict=True)))
    seconds = await asyncio.gather(*(bounded(f"Follow-up {i}", t)
                                     for i, t in enumerate(threads)))
    leaks = wrong = 0
    for i, r in enumerate(seconds):
        own = f"[{firsts[i]}]" in r["text"]
        others = sum(1 for j, q in enumerate(firsts) if j != i and q in r["text"])
        wrong += not own
        leaks += others
    return {"conversations": n, "first_outcomes": outcomes(firsts_r),
            "follow_up_outcomes": outcomes(seconds),
            "follow_ups_missing_own_context": wrong, "cross_conversation_leaks": leaks}


async def memory(client, rounds=6):
    """Repeat the overload burst: RSS should level off, not climb every round."""
    pid, rss = (await stats(client))["pid"], []
    for _ in range(rounds):
        await overload(client)
        await settle(client)
        rss.append(round(int((await ps("-o", "rss=", "-p", str(pid)))[1].split()[0]) / 1024, 1))
    return {"rounds": rounds, "questions_per_round": 40, "rss_mb_after_each_round": rss,
            "growth_last_3_rounds_mb": round(rss[-1] - rss[-3], 1)}


async def readiness(client):
    up = (await client.get(f"{PREFIX}/health/ready")).status_code
    await client.post("/loadtest/ready", json={"ok": False})
    down = await client.get(f"{PREFIX}/health/ready")
    live = (await client.get(f"{PREFIX}/health/live")).status_code
    await client.post("/loadtest/ready", json={"ok": True})
    back = (await client.get(f"{PREFIX}/health/ready")).status_code
    return {"ready_before": up, "ready_while_db_down": down.status_code,
            "status_while_db_down": down.json()["status"], "live_while_db_down": live,
            "ready_after_recovery": back}


async def shutdown(client, n=6):
    pid = (await stats(client))["pid"]
    tasks = [asyncio.create_task(ask(client, f"In flight at shutdown {i} [slow]", tid()))
             for i in range(n)]
    await asyncio.sleep(1.0)
    s = await stats(client)
    t0 = time.perf_counter()
    os.kill(pid, signal.SIGTERM)
    await asyncio.sleep(0.3)
    try:
        late = (await ask(client, "Asked after SIGTERM", tid()))
        late_status = late["status"] if late["status"] else (late["error"] or {})
    except Exception as exc:  # noqa: BLE001
        late_status = type(exc).__name__
    rs = await asyncio.gather(*tasks)
    while True:
        alive = (await ps("-p", str(pid)))[0] == 0
        if not alive or time.perf_counter() - t0 > 60:
            break
        await asyncio.sleep(0.1)
    return {"in_flight_at_sigterm": s["tasks"], "outcomes": outcomes(rs),
            "completed_with_done": sum(r["done"] is not None for r in rs),
            "question_after_sigterm": late_status,
            "process_exit_s": round(time.perf_counter() - t0, 2), "process_exited": not alive}


def invariant_failures(rep: dict) -> list[str]:
    m, out = rep["measured"], []
    if rep["lost_turns"]:
        out.append(f"lost turns: {rep['lost_turns']}")
    for name, r in m.items():
        srv = r.get("server") or {}
        if srv.get("tasks_after") or srv.get("open_streams_after"):
            out.append(f"{name}: tasks/streams left open {srv}")
        if r.get("refused_without_retry_after"):
            out.append(f"{name}: refusals without Retry-After")
        if r.get("busy_after_queue_wait"):
            out.append(f"{name}: accepted then refused inside the stream")
    if "leakage" in m and (m["leakage"]["cross_conversation_leaks"]
                           or m["leakage"]["follow_ups_missing_own_context"]):
        out.append(f"leakage: {m['leakage']}")
    if "disconnect" in m and m["disconnect"]["turns_finished_after_hangup"] != \
            m["disconnect"]["accepted"]:
        out.append(f"disconnect: {m['disconnect']}")
    if "health" in m and m["health"]["errors"]:
        out.append("health errors")
    if "same_thread" in m and m["same_thread"]["outcomes"].get("429") != 1:
        out.append(f"same_thread: {m['same_thread']['outcomes']}")
    if "readiness" in m and (m["readiness"]["ready_while_db_down"] != 503
                             or m["readiness"]["live_while_db_down"] != 200):
        out.append(f"readiness: {m['readiness']}")
    return out


SCENARIOS = {"health": health, "conversations": conversations, "steady": steady,
             "same_thread": same_thread, "cache": cache, "overload": overload,
             "disconnect": disconnect, "failures": failures, "leakage": leakage,
             "memory": memory, "readiness": readiness}


async def main(args) -> dict:
    host = urlparse(args.base).hostname
    if host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        raise SystemExit(f"refusing non-local target {host}; see --allow-remote")
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
    async with httpx.AsyncClient(base_url=args.base, timeout=90, limits=limits) as client:
        first = await stats(client)
        report = {"measurement": MEASUREMENT,
                  "base": args.base, "server": {"model_ms": first["model_ms"],
                                                "capacity": first["capacity"]},
                  "targets": TARGETS, "measured": {}}
        names = args.only or list(SCENARIOS)
        for name in names:
            with Sampler(first["pid"]) as sampler:
                result = await SCENARIOS[name](client)
            after = await settle(client)
            result["server"] = {**sampler.result(), "tasks_after": after["tasks"],
                                "open_streams_after": after["open_streams"]}
            report["measured"][name] = result
            print(f"{name}: {json.dumps(result)}", flush=True)
        final = await stats(client)
        report["lost_turns"] = final["turns_started"] - final["turns_ended"] - final["tasks"]
        if args.shutdown:
            report["measured"]["shutdown"] = await shutdown(client)
            print(f"shutdown: {json.dumps(report['measured']['shutdown'])}", flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    ap.add_argument("--shutdown", action="store_true",
                    help="end by sending SIGTERM to the harness (it exits)")
    ap.add_argument("--allow-remote", action="store_true")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if an invariant breaks (timing is never checked: CI is noisy)")
    a = ap.parse_args()
    rep = asyncio.run(main(a))
    print(f"lost_turns: {rep['lost_turns']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep, fh, indent=2)
    if a.check:
        broken = invariant_failures(rep)
        for b in broken:
            print(f"INVARIANT BROKEN: {b}")
        raise SystemExit(1 if broken else 0)
