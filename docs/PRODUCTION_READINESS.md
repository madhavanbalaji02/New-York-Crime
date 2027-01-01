# Production readiness: NYC Crime chat assistant

Status as of 2026-12-17, branch `rag-production-readiness`. Two rounds of hardening (sections
1 and 1b) have been built and tested locally but **not deployed, and not run against the live
model**. The design is in `rag/DESIGN.md`, rollout in `deploy/RUNBOOK.md`, evaluation in
`rag/EVALS.md` and load testing in `rag/loadtest/README.md`. This document covers what was
hardened, how to verify it, how to operate it, and what remains open.

> **Capacity statement.** The assistant runs on Groq's **free tier**: about 8K tokens a minute
> and 200K a day for the main model, shared with the project's other bot. One question costs
> a few thousand tokens. That is enough for a **portfolio demo only**: a handful of
> visitors, a few dozen questions a day. Real public use needs a paid model plan (see "Needs
> paid infrastructure or credentials").

## 1. What was fixed

| Area | Problem | Fix | Where |
|---|---|---|---|
| Labels | Chat said records start "since 2001"; data starts in 2006 | Labels say 2006; regression test | `frontend/src/components/chat/*`, `frontend/tests/labels.test.mjs` |
| Safety score | "Safety score" column and map tooltip implied parks, cemeteries, airports and Rikers Island were safest | Removed from the UI. API field kept but marked deprecated, with an explanation. DB column kept | `CrimeTypeTable.tsx`, `CrimeMap.tsx`, `api.ts`, `backend/.../schemas/studio.py`, `airflow/.../gold_ml/studio.py` |
| Summaries | June–August average computed as 5 (missing months counted as 0) instead of 20; rates and bounds summed; truncation not reported | Metric-aware summary (additive / ratio / non-additive / dimension). Missing periods reported as missing; complete domains generated in SQL; truncation stated | `rag/.../metrics.py` |
| Routing | Recent data went to the graph by default; the LLM wrote every query | Structured semantic plan with deterministic routing: Postgres by default, Neo4j only for relationships. Parameterised SQL compiler; no model-written SQL or Cypher (the earlier fallback was removed: it could drop a limit without saying so) | `semantic.py`, `compiler.py`, `agent.py` |
| Safety wording | "Safest"/"most dangerous" answered with raw counts and safety language | Always population-adjusted (residential areas with ≥ 1,000 residents only). Phrased as complaints per 100,000 residents; validator rejects "safe"/"dangerous" | `semantic.py`, `compiler.py`, `evidence.py`, prompts |
| Ranking direction | "Lowest crime rate" ranked highest first when the planner left `sort` out | Direction set by deterministic rules | `semantic.py` (found by the new Postgres-backed test) |
| Follow-ups | Rebuilt from a shortened previous answer | Merge into the stored previous plan, entities, parameters and dataset version | `semantic.merge_follow_up`, `agent.plan_node` |
| Forecasts | One area only | Every area, labelled; clarification above 6 areas; out-of-coverage dates clamped (and said) or refused | `agent.forecast_analyst` |
| Forecast conversations | An area-less forecast ran citywide; an unsupported target (Murder) queried an empty forecast and answered "No records matched"; one-word replies lost the stored crime type | Slots (target, area, window) filled deterministically across turns from stored state; fixed questions with no model call or query while one is missing; unsupported targets listed; empty forecasts classified (not generated, outside horizon, stale, no matching rows), never shown as zero; forecast freshness in readiness (not gating) | `forecast_slots.py`, `agent.plan_node` / `route_node` / `forecast_analyst` |
| Failed turns (2026-12-18) | A turn that failed after planning (query error, answer-model error, validator crash, rate limit) left its forecast slots, plan and places in the checkpoint; the next short reply in that thread was read against the failed request. Any unexpected error ended as a generic "Something went wrong" whose log carried the exception message | Transactional turns: only the answer node commits `forecast_slots`/`last`, and only for answered, clarify, unavailable and off-topic outcomes. Failure logs name the kind (model / query / internal), the exception type and the code location only. A malformed claim is a rejection, not a crash | `agent.answer` (`COMMIT_OUTCOMES`), `api._answer`, `evidence.validate_answer` |
| Quantitative forecast follow-ups (2026-12-18) | "Total and mean of those forecasts" had no deterministic path (planner, then an answer model forbidden to do arithmetic); compound questions with lineage and evaluation were not representable | Arithmetic (total, mean, min, max, day count) in code over full-precision point forecasts, re-running the stored request, checked as typed derived evidence; daily bounds never summed and no weekly interval built; lineage from forecast-ledger rows matched to the rows shown ("not recorded" otherwise); evaluation from the closest stored slice, n < 30 insufficient; per-part outcomes in `done.parts`; partial answers instead of errors | `quant.py`, `agent.forecast_analyst` / `_quant_sections`, `claims._derived`, `tools/forecast.py` |
| Answers | Model output streamed unchecked | Evidence packet, then a post-generation validator (traceable numbers; area, period and crime type; no safe, probability, causal or individual-risk claims). Regenerate once, else a data-only answer | `evidence.py`, `agent.answer` |
| Concurrency | Bare `create_task`; unbounded queue; no per-conversation lock; no drain | Global capacity (503 + Retry-After), one turn per conversation (429 + Retry-After), task registry, bounded SSE channel with heartbeats and disconnect handling, drain on shutdown | `concurrency.py`, `api.py` |
| Cache | Keyed by question and day; stored any answered turn, including the question text | Plan / result / answer caches keyed by plan or query hash plus dataset, prompt and model versions. Results separate from prose; validated answers only; no question text or coordinates | `answer_cache.py` |
| Health | One endpoint | `/health` (unchanged contract), `/health/live`, `/health/ready` | `api.py` |
| Logs | Could contain user place names, quoted answer text, URLs with addresses or coordinates | One JSON line per turn with per-stage latency and outcome. Error text redacted; validator findings logged as categories | `observability.py`, `agent.py`, `tools/places.py` |
| Dependencies | react-router 6 (4 advisories); pyarrow 18.1.0 (PYSEC-2026-113) | react-router 7.18.8 (v7 imports). MLflow, LightGBM, scikit-learn and PyArrow ≥ 23.0.1 (resolved 26.0.1) moved to a training-only `ml` extra | `frontend/package.json`, `backend/pyproject.toml`, `backend/Dockerfile` |
| Headers | No security headers; inline theme script; Vega needs `eval` | HSTS, nosniff, Referrer-Policy, CSP (`script-src 'self'`, no unsafe-eval, `frame-ancestors 'none'`), Permissions-Policy on static (`_headers`), API (Worker) and origin (nginx) responses. Theme script external; Vega runs through `vega-interpreter` | `frontend/worker/security-headers.js`, `public/_headers`, `nginx-security-headers.conf`, `public/theme-init.js`, `VegaChart.tsx` |
| Abuse limits | Per-visitor chat limit only | Global nginx limits added: 40 questions/min shared, 24 open streams (503 + Retry-After). Per-visitor limit kept | `frontend/nginx.conf`, `nginx-site.conf` |
| Bundle | 1,041.80 kB main chunk | Pages, map and trend chart lazy-loaded (Vega was already lazy); forecast table paginated (20 rows a page) | `App.tsx`, `ForecastPage.tsx`, `CrimeTypeTable.tsx` |
| Evals | 45 cases; accuracy only; manual | 72 cases across 14 new categories. Tracked: routing, entities, executable, semantic, numeric, follow-up, privacy, language, truncation, p50/p95, LLM calls. Scheduled/manual workflow; optional deploy gate | `rag/.../evals/`, `.github/workflows/chat-eval.yml`, `deploy.yml` |

## 1b. Second round (claims, resolution, images, load)

| Area | Problem | Fix | Where |
|---|---|---|---|
| Answer validation | Number tracing was lexical: a number found anywhere in the evidence passed, even when attached to the wrong area or row | Typed claims bound to query, row and column, checked for value, unit, dimensions, rate parts, ranking order and ties, comparisons, periods and forecast bounds. Prose numbers must belong to a checked claim; wrong-row sentences and unstated truncation rejected | `claims.py`, `evidence.py`, `agent.validated_answer`, prompts |
| Data-only answer | Years printed as "2,024" | Labels printed as text | `evidence.py` |
| Periods | Relative dates resolved by the model, in UTC or not at all | Resolved in code in New York time against the latest data date; shown to the user ("Read as: …", `resolved` SSE event) | `resolve.py`, `agent.plan_node`, `frontend/src/chat/resolved.ts` |
| Entities | Misspelled crime types and borough aliases depended on the model; a close second neighborhood match was silently dropped | Catalog and alias matching with fuzzy cut-offs; allowlists; ambiguous places become a clarification | `resolve.py`, `knowledge/lookup.py`, `agent.route_node` |
| Crime-type matching | "grapes" matched Rape (substring) | Word-start matching | `semantic.crime_types_in` |
| Sort direction | Per-rider, arrests-per-100 and share rankings could sort the wrong way | Deterministic direction for every ratio metric | `semantic.py` |
| Multi-area SQL | `q.*` in multi-area blocks failed the read-only guard | Explicit column lists (sqlglot) | `compiler.py` |
| Crime-type shares | Declined to the LLM SQL fallback | Compiled deterministically | `compiler.py` |
| Privacy | Case-sensitive pattern missed "WHERE DOES…" | Case-insensitive; named-person and exact-address requests refused before planning. Since 2026-12-18 the refusal runs in `api.chat` before any model, query, cache or memory: zero model calls, no quota | `resolve.py`, `api.py` |
| Admission | Capacity was checked at the door but claimed later, so a burst got 200 + an in-stream "busy" error | Capacity reserved synchronously at admission; the burst now gets 503 + Retry-After | `concurrency.Capacity.reserve`, `api.chat` |
| Backend image | One image with the ML stack (1.27 GB; old images ship pyarrow 18.1.0, PYSEC-2026-113) | `api` target 436 MB, no ML packages, uid 10001; `training` target 1.27 GB for Airflow; smoke tests for both in CI | `backend/Dockerfile`, `backend/scripts/image_smoke.py`, compose, predict DAG |
| Dev dependencies | Vite ≤ 6.4.5 / esbuild advisories (dev server); `virtualenv` PYSEC-2026-4379 (backend dev) | Vite 8.4.4 + plugin-react 6.3.1: `npm audit` 0 for production and full. virtualenv 21.18.1 | `frontend/package*.json`, `backend/uv.lock` |
| Static caching | `/assets/` sent two `Cache-Control` headers | One: `public, max-age=31536000, immutable` | `frontend/nginx-site.conf` |
| Evaluation | Live suite only | 243-case offline suite in CI (no model, no quota) | `evals/offline.py`, `evals/offline_cases.yaml`, `rag/EVALS.md` |
| Load | Untested | Load/failure harness and driver; invariant check in CI | `rag/loadtest/` |
| DB role check | Manual | `rag/scripts/verify_readonly.py` (no credentials printed; exit 1 if anything is writable) | `rag/scripts/` |

## 2. How to verify

```bash
# Chat service: lint + unit tests (the compiled-SQL tests are skipped without a database)
cd rag && uv run ruff check src tests loadtest && uv run pytest -q
# Offline eval (243 cases, no model) and the load invariants (fake model; see rag/loadtest)
uv run python -m nyc_crime_rag.evals.offline
uv run uvicorn loadtest.harness:app --port 8765 &  uv run python -m loadtest.run --check
# Compiled SQL against a scratch PostgreSQL (synthetic data; never the real database)
docker run --rm -d --name rag-sql-test -e POSTGRES_PASSWORD=test -p 127.0.0.1:55432:5432 postgres:16-alpine
RAG_TEST_PG_DSN=postgresql://postgres:test@127.0.0.1:55432/postgres uv run pytest -q
docker stop rag-sql-test

# Backend (the ml extra is needed for the forecasting tests)
cd backend && uv sync --locked --dev --extra ml && uv run ruff check . && uv run black --check . && uv run pytest -q
# Backend images: serving (api) and training, each smoke-tested
docker build --target api -t nyc-crime-backend:test backend
docker build --target training -t nyc-crime-backend-training:test backend
# then: backend/scripts/image_smoke.py api|training (as in CI's backend-images job)

# Airflow, with the forecast ledger tests against a scratch PostgreSQL (synthetic data)
cd airflow && uv run ruff check . && LEDGER_TEST_PG_DSN=postgresql://postgres:test@127.0.0.1:55432/postgres uv run pytest -q

# Frontend
cd frontend && npm ci && npm run lint && npm test && npm run build && npm audit --omit=dev

# Dependency audits
uv export --locked --no-dev --extra ml --no-hashes --format requirements-txt > /tmp/req.txt   # in backend/
uvx pip-audit -r /tmp/req.txt --no-deps --disable-pip

# Compose overlays (as CI does)
cd infra && cp .env.example .env && docker compose config --quiet && ... && rm .env
```

CI (`.github/workflows/ci.yml`) runs all of this on every PR. The `rag` job has its own scratch
Postgres service, so the 40 compiled-SQL checks run with no model quota.

**Live accuracy suite** (spends Groq quota; run before a release, not per commit):

```bash
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run --min-accuracy 0.85 \
    --min-privacy 1.0 --min-language 0.95 [--category ambiguity,multi-area]
```

## 3. Operating it

### Health endpoints

| Endpoint | Use | 200 when |
|---|---|---|
| `GET /rag-api/health/live` | liveness (restart only if this fails) | the process answers |
| `GET /rag-api/health` | container healthcheck; chat page status (unchanged) | Postgres and the conversation memory answer |
| `GET /rag-api/health/ready` | monitoring, the eval workflow, a load balancer | Postgres, memory, model quota, queue room and not draining. Also reports graph health, `graph_lag_days`, `versions_agree` (Postgres and Neo4j hold the same latest date), embeddings, capacity and running tasks |

`ready` returns `degraded` (still 200) when only optional parts are down (graph, embeddings,
graph freshness): the assistant answers from Postgres without them.

### Limits (environment variables, rag service)

| Setting | Default | Meaning |
|---|---|---|
| `MAX_ACTIVE_TURNS` | 4 | questions answered at once |
| `MAX_WAITING_TURNS` | 8 | questions queued for a slot; beyond this → 503 + Retry-After |
| `SLOT_WAIT_S` | 45 | longest a queued question waits |
| `MAX_PENDING_PER_THREAD` | 2 | one running + one waiting per conversation; beyond → 429 |
| `RETRY_AFTER_S` | 30 | Retry-After on capacity refusals |
| `SSE_QUEUE_SIZE` / `SSE_HEARTBEAT_S` | 256 / 15 | stream buffer; `: ping` comment interval |
| `SHUTDOWN_GRACE_S` | 20 | drain time for running turns (compose `stop_grace_period: 45s` covers uvicorn's 20 s plus this) |
| `GRAPH_MAX_LAG_DAYS` | 10 | readiness: graph may lag Postgres by this much |

In front of the service, nginx allows 3 questions a minute per visitor (burst 5) and 40 a minute
for everyone together; past either it answers 429 with `Retry-After: 60`. More than 24 open
streams together get 503 with `Retry-After: 30`. Clients should wait `Retry-After` seconds
before retrying.

### Logs

Each question produces one line on the `nyc_crime_rag.metrics` logger:

```
turn {"outcome": "answered", "route": "compiled", "stages": {"planner": {"ms": 812.4, "outcome": "ok", "runs": 1}, ...},
      "llm_calls": 2, "follow_up": false, "result_cache": "miss", "validation": "passed", "dataset_version": "pg:...;graph:...", "models": [...]}
```

It never contains the question, prompts, query parameters, coordinates or secrets. Error
messages go through `observability.redact()`. Langfuse traces still record the question and
answer for quality review; the chat page says so.

### Caches

`chat_cache` (kind = result | plan | answer) expires after 2 days. Entries are invalidated by
key when the data (dataset version), the prompts (prompt hash) or the model change; no manual
flush is needed after a load or a deploy. The legacy `answer_cache` table is no longer written
and is pruned as its rows age; it can be dropped later (not done: no destructive migrations).

### Eval workflow and deploy gate

* `.github/workflows/chat-eval.yml`: manual (`workflow_dispatch`, optional categories and
  threshold) or weekly, **never on pull requests**. Runs on a self-hosted runner labelled
  `nyc-crime` on the host that serves the stack; scheduled runs need the repository variable
  `CHAT_EVAL_ENABLED=true`. Uploads `chat-eval.json` (scorecard + metrics).
* `deploy.yml` → job `eval-gate`: with `CHAT_EVAL_GATE=true`, the website deploy requires the
  latest successful eval to be at most `CHAT_EVAL_MAX_AGE_DAYS` (8) old with accuracy ≥
  `CHAT_EVAL_MIN_ACCURACY` (0.85). It reads the artifact, so it spends no quota.

### Rollout (not done here)

Step by step, with checks and rollback: [deploy/RUNBOOK.md](../deploy/RUNBOOK.md). In short:
take a Proxmox snapshot and a `pg_dumpall`, tag the running images `:rollback`, build
`backend rag frontend` **and** `--profile training backend-training` (the nightly forecast now
runs the training image), `docker compose up -d`, verify (health, the non-root API image with no
ML packages, `verify_readonly.py`, one question), deploy the Worker, then run the live eval in
three batches over three days. No database migration.

## 4. Not completed / known gaps

* **Live evals not run.** Neither the 72-case live suite nor any real-model latency
  measurement has been run on this version; nothing here claims live accuracy. The offline
  suite (243/243) shows the deterministic code meets its specification on cases written with
  it. It does not show that the real planner reads questions correctly, or that the real
  writer's answers pass validation at a useful rate. The fallback (data-only) rate is
  unmeasured.
* **Planner dependence.** The semantic plan still comes from the LLM planner. Code corrects the
  known failure modes (periods, catalogs, aliases, sort direction, ambiguity), but a misread
  question can still produce a well-validated answer to the wrong question.
* **Claim validation limits.** Claims are checked against the cells they cite, and every prose
  number must belong to a claim. Matching a sentence to its claim is heuristic, though: it
  flags a sentence that names a different row's label, but cannot catch every way of attaching
  a correct number to the wrong noun. Validation adds one answer's latency when it regenerates,
  and the answer is shown after validation (in chunks), not token-streamed.
* **Load numbers are from a harness.** The model and databases were fakes and the machine was a
  laptop. Overload, isolation, disconnect, failure and shutdown behaviour are measured.
  Production latency and throughput on VM 101 are not.
* **Single process.** Capacity and per-conversation locks are in-process. The deployment runs
  one uvicorn worker; more workers or replicas would need a shared limiter.
* **Bundle.** Vega (`embed` chunk, 771 kB, gzip 268 kB with Vite 8) loads only when a chat
  answer has a chart, but it is still one large chunk.
* **Inline styles.** The CSP allows `style-src 'unsafe-inline'` (Leaflet, Recharts and Framer
  Motion set style attributes). Scripts are strict.
* **Forecast accuracy is not yet measured in production.** The forecast ledger
  ([FORECAST_LEDGER.md](FORECAST_LEDGER.md)) records every issued forecast, both the studio's
  per-crime-type and the backend's daily area totals, and scores each once its day is
  finalized. NYPD publishes quarterly and the finalization lag is 30 days, so the first
  forward metrics arrive months after deployment.
* **No promotion gate.** Champion/challenger decisions are report-only, with no thresholds:
  until finalized production outcomes exist, each report says "promotion gate unavailable —
  insufficient finalized production outcomes". Every nightly run is still promoted
  (`promoted_without_gate`).
* **Backtests on the VM are unmeasured.** The rolling-origin backtest is manual and
  resource-guarded (one training process, memory, disk, ledger size). Its duration on the VM
  has not been measured; synthetic runs in a 4-CPU container took 28–103 s and peaked at
  0.5–1.0 GB.
* **Production cause of the 2026-12-18 generic errors is inferred, not observed.** Offline, every
  deterministic stage handles the exact production messages; the generic error is by
  construction an unclassified exception, and the reachable ones are at the model boundary
  (a Groq 4xx/5xx other than 429, a timeout, or a planner reply the schema refused, e.g.
  after a 429 moved the call to the fallback model). The VM logs were not read for this fix.
  Those failures now keep the conversation intact and log their kind, but they still end the
  turn with the safe generic message (pinned by the privacy suite).
* **Quantitative parts are read from words.** Aggregation, lineage and evaluation requests
  are recognised by phrase patterns, not by the planner schema; unusual phrasings fall back
  to a plain forecast. Only five operations are supported; no weekly intervals; no lineage or
  evaluation for borough/citywide sums. Lineage covers only rows whose served value is the
  one the ledger issued (a later retrain from the same data cutoff has no lineage).
* **Evaluations are expected to be absent** while the evaluation DAG is paused: answers say
  "No finalized matching evaluation is available yet."
* **Legacy table.** `answer_cache` is no longer written; dropping it is a destructive migration
  and was left out.

## 5. Needs paid infrastructure or credentials

| Need | Why | Without it |
|---|---|---|
| Paid model API (Groq Developer plan or similar) | Free tier ≈ a few dozen questions a day, shared | Portfolio demo only; capacity refusals and "busy" answers under any real load |
| A self-hosted GitHub Actions runner on the host (label `nyc-crime`) + repository variables | The live eval must reach the running stack | Run the suite by hand with `docker exec` |
| Cloudflare API token / account (already used by `deploy.yml`) | Deploying the Worker with the new headers | Headers apply only on the self-hosted origin (nginx) |
| Langfuse keys (existing) | Traces and user feedback | Per-stage logs still work; no traces |
| Optional: external uptime / alerting on `/rag-api/health/ready` | Notice quota exhaustion, stale graph, full queue | Check the endpoint manually |
