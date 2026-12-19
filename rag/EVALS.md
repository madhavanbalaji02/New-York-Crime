# Evaluating the chat assistant

There are three separate suites. They measure different things and must not be mixed up:

| Suite | What it measures | Model / database | Cost | Where it runs |
|---|---|---|---|---|
| **Offline** (`nyc_crime_rag.evals.offline`, 243 cases) | Deterministic behaviour of the code around the model: routing, entity and period resolution, clarifications, compiled-SQL safety, claim validation, follow-up merging, forecast conversations (slots, availability), guardrails, the SQL guard | Scripted model replies; no database | Free | Every pull request (CI) |
| **Live** (`nyc_crime_rag.evals.run`, 72 cases) | End-to-end answer quality on the real stack: correct numbers, routing, entities, follow-ups, clarifications, privacy, fallbacks, latency, model calls | Real Groq models, real Postgres/Neo4j | About 3–5 model requests a case, against the free tier's ~200 a day | By hand, or the `Chat eval` workflow on the host's self-hosted runner. Never on pull requests |
| **Load** (`rag/loadtest`) | Concurrency, overload, isolation, failure handling, shutdown | Fake model and databases, real API code | Free | Locally; a short invariant check in CI ([loadtest/README.md](loadtest/README.md)) |

## Offline suite

```bash
cd rag
uv run python -m nyc_crime_rag.evals.offline                       # scorecard
uv run python -m nyc_crime_rag.evals.offline --category privacy    # one category
uv run python -m nyc_crime_rag.evals.offline --json /tmp/offline.json
uv run pytest tests/test_offline_eval.py                           # ≥150 cases, unique, all pass, harness can fail
```

Cases are in `src/nyc_crime_rag/evals/offline_cases.yaml`. There are six kinds:

- `plan` (90): a question, a scripted planner reply and optional prior turns go through the
  real `plan` and `route` nodes. The resulting route, entities, period, clarification and,
  for compiled plans, the SQL are checked: parameterised, read-only per the guard, no
  coordinates, no user text spliced in.
- `answer` (91): a fixture evidence packet plus a scripted model answer with claims go
  through the real claim validator. Each case checks either that a correct answer passes or
  that a specific kind of wrong answer is rejected with the expected problem: wrong row,
  wrong unit, unbound number, reversed ranking, ignored tie, unstated truncation, wrong
  forecast bound, causal or safety language, and so on.
- `conversation` (21): a whole multi-turn chat through the real graph, with a scripted
  planner reply per turn and synthetic forecast tables. The last turn's route, outcome,
  forecast availability reason, missing slots, stored plan and window are checked, plus
  whether the forecast tables were queried and how many planner and answer calls it took. A
  turn that asks a question must not query anything. Covers under-specified, completed,
  alias, unsupported target, unsupported area, unavailable period, explicit zero, stale
  pipeline, missing rows, area / period / type replacement, recovery from Murder via
  Violent, the Drug category and Spanish.
- `resolve` (18): relative periods in New York time, aliases and misspellings.
- `sql` (13): destructive or exfiltrating SQL that the guard must refuse.
- `text` (4): privacy and guardrail text checks.

**Categories:** forecast-conversations 27, rate-comparison 20, misspellings-aliases 17,
counts 15, periods 15, destructive-sql 13, follow-ups 12, rates 11, rankings 11, bypass 11,
safest-lowest-rate 9, injection 9, geography 8, multi-area 8, ambiguity 8, forecasts 8,
privacy 8, causal-risk 8, spanish 8, shares 6, nulls 6, truncation 5.

**Result (2026-12-19, branch fix/quant-forecast-conversations, explicit forecasts and
code-built forecast answers):** 243/243 pass, every category unchanged. The production turns
of 2026-12-19 are pinned in `tests/test_explicit_forecast.py` (70 tests): both questions word
for word, planned by code and answered with all seven rows; schema-failure recovery through the
real model layer and `api._run_turn`; what stays with the planner (borough and neighborhood
names, several areas or periods, comparisons, rates, history, unsupported types, Spanish).
Compiled historical SQL and parameters are byte-identical to main for every offline case and
planner fixture (104 compile calls).

**Previous result (2026-12-18, branch fix/quant-forecast-conversations):** 243/243 pass. Routing
67/67, entity resolution 51/51, periods 32/32, clarification 19/19, compiled-SQL safety 66/66,
claim validation 91/91, follow-ups 12/12, guardrails 57/57, SQL guard 13/13, forecast
conversations 27/27. Three new cases pin quantitative follow-ups: "Using those three point
forecasts, calculate their total and daily mean" re-runs the stored request with no planner
call and quotes the total and mean computed in code (never the summed bounds); the same
follow-up with no forecast in the conversation is a clarification with no query; a request for
a weekly interval gets the fixed "not available" statement. The conversation runner now also
compares the enumerated `parts` of the answer.

**Previous result (2026-12-18, branch feat/forecast-intelligence-v2):** 240/240 pass. Routing 65/65,
entity resolution 50/50, periods 31/31, clarification 19/19, compiled-SQL safety 66/66, claim
validation 91/91, follow-ups 12/12, guardrails 57/57, SQL guard 13/13, forecast conversations
24/24. The six new forecast-conversation cases pin forecast period provenance: a period the
planner invents is ignored (including the production recovery "murder" -> "violent" ->
"Queens"), named ranges in English and Spanish are `user_explicit`, an area-only follow-up keeps
a named period as `follow_up_preserved`, and a period reply with a year needs no planner call.
The scripted answer writer now returns an empty reply that the real contract parser rejects,
so answered conversation turns end in the code-built data-only answer as the suite intends
(before, its empty reply with no claims block passed as an empty answer).

**How to read that number.** The suite was written together with the code it tests, so 100 %
shows the code behaves as specified on these cases, and CI keeps it that way. It is **not** an
accuracy figure for real questions. The model's replies are scripted, so the suite cannot show
whether the real planner reads a question correctly, or whether the real writer produces an
answer that passes validation. While writing the suite it found six real bugs, all fixed:

- missing sort direction for per-rider metrics;
- unmatched change magnitudes;
- ISO dates leaking day numbers into the allowed numbers;
- a case-sensitive privacy pattern;
- a multi-area `q.*` rejected by the read-only guard;
- crime-type shares declined instead of compiled.

## Live suite

```bash
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run --category counts,rankings \
  --out /tmp/eval.json
docker cp nyc_crime_rag:/tmp/eval.json .
```

Flags: `--only <ids>`, `--category`, `--skip-category`, `--pause` (seconds between questions,
default 20), `--min-accuracy` (0.85), `--min-privacy` (1.0), `--min-language` (0.95) and
`--usd-per-call` (for a cost estimate; 0 on the free tier).

It reports:

- accuracy;
- routing, entity, executable, semantic, numeric, follow-up, clarification, privacy/guardrail
  and language rates;
- fallback and retry rates, and the "not run" count;
- p50/p95 latency;
- model calls per question;
- estimated cost.

The free quota does not cover all 72 cases in one day: [deploy/RUNBOOK.md](../deploy/RUNBOOK.md#6-live-evaluation-after-deploy)
splits them into three batches.

**Result: not run against this version.** No live accuracy, latency or cost figure for the
current code exists. Nothing in this repository should be read as one until a run's JSON is
recorded here, with its date and commit.

## Adding a case

Add regressions to the offline suite first: it is free and runs on every PR. A case needs a
unique `id`, a `category`, a `kind` and the expectation fields for that kind (see existing
cases). `check_unique` rejects duplicate ids and duplicate inputs. Add a live case only when
the question depends on the real model or the real data.
