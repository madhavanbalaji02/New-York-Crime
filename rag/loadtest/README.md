# Load and failure tests

These tests check how the chat API behaves under concurrency and failure: admission and overload,
per-conversation locks, SSE streaming, client disconnects, the answer cache, isolation between
conversations, readiness and graceful shutdown. They do **not** measure answer quality (that is
`nyc_crime_rag.evals`) or real model latency.

| File | What it is |
|---|---|
| `harness.py` | The production `nyc_crime_rag.api` app. The LangGraph agent, the model, the databases and the answer-cache table are replaced by fakes (`FakeGraph`, in-memory cache, a readiness switch); Langfuse is off. Validation, capacity, the 503/429 + Retry-After answers, per-conversation locks, the SSE channel and heartbeats, background turn tasks, cache replay and the shutdown drain all run the real code. |
| `run.py` | Async load driver (httpx, no extra dependencies). Samples server RSS/CPU with `ps`. Refuses non-local targets unless given `--allow-remote`. |
| `k6-chat.js` | k6 version of the health and concurrent-question scenarios, for anyone who has k6. **It was not run for the results below** (k6 was not installed). |
| `results/*.json` | Raw output of measured runs. |

## Running

```bash
cd rag
# terminal 1: fake model at 600 ms per answer; default capacity is 4 active + 8 waiting
uv run uvicorn loadtest.harness:app --host 127.0.0.1 --port 8765 --timeout-graceful-shutdown 20
# terminal 2: every scenario, ending with SIGTERM to the harness
uv run python -m loadtest.run --shutdown --json loadtest/results/<date>-local-harness.json
# a subset of scenarios
uv run python -m loadtest.run --only overload leakage
```

`LOADTEST_MODEL_MS` sets the fake answer time. Capacity comes from the same settings as
production: `MAX_ACTIVE_TURNS`, `MAX_WAITING_TURNS`, `MAX_PENDING_PER_THREAD`, `SLOT_WAIT_S`,
`RETRY_AFTER_S` and `SHUTDOWN_GRACE_S`.

Never point these tests at nyccrime.fyi or at anything that calls Groq: every question spends
the free model quota, and the public site is not a test target.

## Targets (goals, not results)

| Target | Value |
|---|---|
| Health endpoint p95 | < 250 ms |
| Cached answer, time to first token, p95 | < 2 s |
| Memory | levels off under repeated bursts (no unbounded growth) |
| Lost turns (started and never finished or failed) | 0 |
| Overload | refused with 503/429 **and** a `Retry-After` header, never a hang |
| Cross-conversation leakage | 0 |
| Graceful shutdown | in-flight turns finish within `SHUTDOWN_GRACE_S` (20 s); compose gives the `rag` container `stop_grace_period: 45s` |

## Measured: 2026-12-17, local harness

**Environment:** Apple M3 Pro (11 cores, 18 GiB), macOS. Python 3.15.3 (the rag uv venv),
one uvicorn worker. Fake model at 600 ms per answer; capacity 4 active + 8 waiting; 2 questions
pending per conversation. Client and server ran on the same machine.
Raw data: [`results/2026-12-17-local-harness.json`](results/2026-12-17-local-harness.json).

| Scenario | Result |
|---|---|
| Health: 400 requests, 20 concurrent | 0 errors, 1,024 req/s; `/health/live` p50 13.8 / p95 52.0 / p99 61.9 ms; `/health/ready` p50 13.8 / p95 46.6 / p99 79.3 ms |
| 20 new conversations at once | 12 answered (4 active + 8 queued), 8 refused 503 with `Retry-After: 30`. Answered: first token p50 829 / p95 1,601 ms; total p50 1,550 / p95 2,317 ms |
| Steady: 4 clients × 3 questions | 12/12 answered, 5.5 answers/s; first token p95 57 ms, total p95 826 ms |
| 3 questions at once in one conversation | 2 answered (one running, one waiting), 1 refused 429 with `Retry-After: 10` |
| Cache: one opening question in 30 new conversations | 29/30 hits (96.7 %; the first is the miss); cached first token p50 1.1 / p95 4.4 / p99 7.3 ms |
| Overload: 40 at once | 12 answered, 28 refused 503 at admission, all 28 with `Retry-After`; refusal p95 23.4 ms; 0 in-stream "busy" errors |
| Disconnect: 10 clients hang up after the first event | 10/10 turns still finished; 0 open streams and 0 tasks afterwards |
| Slow model (10× slower) | answered in 8.0 s; the stream ended with `done` |
| Model 429 | `rate_limited` error event with `retry_after: 30`, then `done` (57 ms) |
| Model timeout | generic `error` event, then `done` (130 ms) |
| DB timeout | `query_error` answer, then `done` (815 ms) |
| Isolation: 20 conversations × 2 questions | 40/40 answered; each follow-up saw its own previous question; 0 cross-conversation leaks |
| Memory: 6 rounds of 40-question bursts | RSS after each round 174.7, 174.6, 174.7, 174.7, 174.7, 174.7 MB (flat) |
| Readiness | `/health/ready` 200 → 503 `not_ready` while the dependency check fails (`/health/live` stays 200) → 200 after recovery |
| Graceful shutdown: SIGTERM with 6 slow turns in flight | 6/6 finished with `done`; the process exited 14.2 s after SIGTERM; a new connection after SIGTERM was refused (uvicorn closes its listener) |
| Lost turns over the whole run | 0 |

Every scenario ended with 0 open SSE streams and 0 running tasks. Peak server CPU in any
scenario was 20 % of one core.

### Bug found by these tests (fixed)

Before the fix, the HTTP handler only *checked* capacity. The turn's task claimed its slot
later, so in a burst every request passed the check. In the first run, 40 simultaneous requests
gave 12 answered, 12 refused with 503 and **16 accepted with HTTP 200 that then failed inside
the stream** with a "busy" error and no `Retry-After` header. Admission now *reserves* a
place synchronously (`Capacity.reserve()`), and the turn turns that reservation into its slot.
The same burst now gives 12 answered and 28 refused 503, all with `Retry-After`
(`tests/test_concurrency.py::test_chat_refuses_a_burst_with_503_not_an_in_stream_error`).

### What these numbers do not show

- **Real latency.** The model is fake. Real first-token time depends on Groq (planner + writer
  calls, validation retries) and on Postgres/Neo4j query time. This needs a live run, and none
  has been done.
- **The deployed host.** Measured on a laptop, not on Proxmox VM 101, and not behind nginx or
  Cloudflare.
- **Persistence cost.** The real checkpointer, `chat_threads` and the answer cache are Postgres
  writes. The harness keeps them in memory.
- **RSS on macOS is approximate.** The OS compresses and reclaims pages, so RSS can drop between
  samples. The memory check is whether RSS levels off, not its absolute value.
- **Multiple workers or replicas.** Capacity and per-conversation locks are per process, by
  design: the deployment runs one worker.
