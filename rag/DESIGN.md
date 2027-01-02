# NYC Crime Chatbot: design (agents + API)

This design is carried over from the Chicago crime project this repository is modelled on; the
agent pipeline, API contract, limits and guards are unchanged. What differs for New York:

- **Areas:** neighborhoods (2020 NTAs, ids like `BK0101`), NYPD precincts, council districts
  and boroughs replace community areas, wards and police districts/beats. `knowledge.lookup`
  matches "75th precinct", "council district 33", NTA codes and borough names by pattern and
  everything else through the full-text index; the neighborhood is the preferred match.
- **No arrest flag on complaints.** The graph holds complaints only; the planner sets
  `about_arrests` and such questions go to `sql_analyst`, which compares the separate `arrests`
  table with complaints (arrests per 100 complaints, never a row-level join).
- **Data lag:** the NYPD publishes quarterly, so "recent" is relative to a latest data date one
  to four months back. Data starts in 2006, not 2001.
- **Forecasts:** `predictions.geography_type` is `precinct | council_district | neighborhood`
  (no naming trap). Citywide and borough forecasts sum the neighborhood rows (NTA codes start
  with the borough code). Studio crime types are stored in Title Case, as in the graph.
- **Window:** `GRAPH_WINDOW_YEARS` (default 5) is one env var read by both the graph sync and
  this service.

Sections below are the original design text with Chicago names updated where they matter,
revised on 2026-12-17 for production readiness (deterministic semantic plans and SQL, evidence
validation, versioned caches, concurrency limits, readiness checks). The operational view of
those changes, with what is still open, is in `docs/PRODUCTION_READINESS.md`.

### What changed on 2026-12-17 (summary)

| Before | Now |
|---|---|
| Graph by default for recent data; SQL for older dates | **PostgreSQL by default**; the graph only for relationship questions (adjacent / bordering areas) |
| Every data query written by the LLM | **Deterministic, parameterised SQL compiler** for the semantic plan; the guarded LLM SQL writer is a fallback for plans the compiler declines |
| Exact summary summed every numeric column and counted a missing month as zero | **Metric-aware summary**: counts add, rates/shares/bounds never do, missing periods are reported as missing, truncation is stated |
| Answer streamed straight from the model | Answer **validated against an evidence packet** (numbers, area, period, crime type, no safe/dangerous, probability, causal or individual-risk claims); regenerated once, else a code-built data-only answer |
| Follow-ups re-read the shortened previous answer | Follow-ups **modify the stored structured plan**, entities, parameters and dataset version |
| One forecast area | Every requested area forecast and labelled, or a clarification above 6 areas |
| Answer cache keyed by question and day; any answered turn | Caches keyed by **plan/query hash + dataset, prompt and model versions**; results separate from prose; only validated answers; no question text stored |
| Bare background tasks, unbounded queue | Global capacity (503 + Retry-After), one turn per conversation (429), task registry, bounded SSE channel with heartbeats, drain on shutdown |
| One health endpoint | `/health` (compatible), `/health/live`, `/health/ready` (DB, memory, graph + freshness, embeddings, model, PG/Neo4j version agreement, queue depth) |

### What changed in the second round (also 2026-12-17)

| Before | Now |
|---|---|
| Validation traced each number in the prose to *some* value in the evidence (lexical) | **Typed claims bound to a cell.** The writer returns the answer, then `<<<META>>>` and JSON claims; each claim names its query, row and column and is checked for metric, value, unit, dimensions, rate parts, ranking order and ties, comparisons, periods and forecast bounds (`claims.py`). Every number in the prose must belong to a checked claim or to the question's context |
| Relative dates resolved by the planner model | **`resolve.check_plan`**: "last month", "past 90 days", "year to date", "este año"… resolved in code in New York time against the latest data date, shown to the user ("Read as: …") |
| Crime types, boroughs and misspellings left to the model | Catalog crime types and borough aliases with fuzzy matching (difflib, cutoff 0.8–0.84), allowlists for every planner identifier, at most 6 areas and top-N ≤ 50 |
| A close second place match silently lost | **Ambiguous places** (another neighborhood within 0.85× of the best match) become a clarification |
| No privacy pre-check | Questions about named people, victims' identities or exact addresses are refused by code in `api.chat`, before capacity, cache, memory, data or any model (zero model calls, no quota) |
| One combined backend image | `api` (serving, no ML stack, non-root) and `training` targets; Airflow runs the training image |
| Capacity checked at admission, claimed later | Capacity **reserved** at admission, so a burst gets 503 + Retry-After instead of an accepted stream that fails |
| Tests only | Plus a 243-case offline eval in CI ([EVALS.md](EVALS.md)) and load/failure tests ([loadtest/README.md](loadtest/README.md)) |

### What changed on 2026-12-18: quantitative forecast follow-ups

| Before | Now |
|---|---|
| A turn that raised after `plan` or `route` left its proposed forecast slots, plan and places in the checkpoint (LangGraph saves after every node), and the next short reply in that thread was read against the failed request | **Transactional turns**: nodes propose `turn_slots`; only the `answer` node commits `forecast_slots` and `last`, and only for `answered`, `clarify`, `unavailable` and `off_topic`. A failure, rate limit, cancellation, `query_error` or `no_valid_query` keeps the previous committed state exactly |
| "Total and mean of those forecasts" went to the planner and then to an answer model told never to do arithmetic: no total, or a generic error | **Deterministic forecast arithmetic** (`quant.py`): total, mean, minimum, maximum and day count over the full-precision point forecasts, re-running the stored typed request with no planner call; typed derived evidence checked by `quant.verify` and the `derived` claim type |
| Compound questions (forecast + arithmetic + lineage + evaluation) had no representation: the extra asks were dropped or left to prose | **Typed parts** read from the user's words: aggregations, weekly-interval request, lineage (forecast ledger rows matched to the rows shown) and evaluation (closest stored `forecast_evaluation` slice, n < 30 insufficient). Each part has its own outcome; a missing evaluation never fails the forecast |
| A claim the validator didn't expect (a list as a comparison relation) raised and ended the turn with the generic error; the API logged the exception with its message | Any malformed claim is a **rejection** (regeneration, then the data-only answer); the API logs the failure kind, exception type and code location only |

### What changed on 2026-12-19: explicit forecasts, structured-output recovery, code-built forecast answers

| Before | Now |
|---|---|
| Every new question went to the planner model. When Groq refused the plan's structured output (400 `json_validate_failed`), `_with_models` let the error escape without trying the fallback model, and the turn ended with the generic error | **Explicit forecast requests are planned by code** (`forecast_slots.explicit_request`) when the message itself names a forecast, exactly one supported crime type, exactly one numbered area (precinct, council district or neighborhood code) and exactly one calendar date or date range not yet past. Anything else, including borough and neighborhood names, a second area or period, comparisons, rates, history, unsupported types, Spanish and privacy requests, goes to the planner as before |
| A planner structured-output failure was the generic "Something went wrong" | **One fallback try** for a reply that does not fit the schema (`json_validate_failed`, LangChain parser or schema errors); the failed model is not marked busy. When every model tried failed that way, the turn ends with the fixed planning message (outcome `planning_error`) and `done`, committing nothing. Authentication, permission, rate limits and other bad requests are not retried as schema failures |
| A forecast answer was written by the answer model and had to bind about 21 figures with claims; any figure the packet did not type (the 80% interval level, the horizon) was `unbound_number`. Two rejections gave the data-only answer, which wrote five rows and "see the table" | **The forecast answer is written by code** (`forecast_answer.py`) from the typed rows: every row (date, point forecast, likely range), what the range is, that daily bounds are never added into a multi-day range, the training-data cutoff and horizon from each row's snapshot batch, and what the values are not. It passes the same validator (one claim per figure, unchanged rules, including the claim cap), checked against the packet plus the typed facts it quotes; the written-answer path's packet is unchanged. The data-only fallback lists every forecast day (up to 62) |

## 1. Decisions already made (not reopened here)

Neo4j holds a rolling 5-full-years window (2021-01-01 onward in 2026), reached **through the
MCP server**. Since 2026-12-17 data questions go to **PostgreSQL by default** (it has every year
from 2006, and the deterministic compiler covers the common questions); the graph is used only
for questions that need graph relationships (areas adjacent to or bordering an area).
Forecasts are read from Postgres. LLM: Groq
`openai/gpt-oss-120b`, same key as `sql_chatbot`. Charts are Vega-Lite specs rendered in the
browser, with data attached by the backend, never typed by the LLM. Memory is per browser tab,
expiring after 24 h of inactivity. Tracing mirrors `sql_chatbot`, in the new Langfuse project
`nyc_crime_project`. Public, rate limited per visitor and globally (nginx) and by the
service's own capacity limits. Local embeddings (bge-base, TEI).
Place names are resolved by lookup first.

## 2. The constraint that shapes everything: Groq's free-tier budget

Groq's published free-tier limits for `openai/gpt-oss-120b` are **30 requests/min, 1K
requests/day, 8K tokens/min, 200K tokens/day**, per organisation, so **shared with the live
text2sql bot**. A naive multi-agent turn (supervisor, then a specialist with the schema, then
a chart agent, then an answer writer, with reasoning tokens) is 8–12K tokens, i.e. **under one
question per minute and ~20 a day** for both bots combined.

Design response, regardless of plan:
- **Two LLM calls per question** on the common path (plan → answer): the compiled SQL needs no
  model. The LLM writes a query only on the graph path or when the compiler declines a plan
  (up to 3 attempts), and a rejected answer is regenerated once. Routing, place-name
  resolution, retrieval, query compilation and validation, answer validation, chart *assembly*
  and window checks are **code, not LLM calls**.
- Compact prompts: a hand-written graph schema (~600 tokens) instead of the raw
  `get_neo4j_schema` dump; the top 3 retrieved examples, not 32.
- `reasoning_effort`: `low` for planning and answering, `medium` for query writing.
- The LLM never sees full result sets: at most 30 rows plus row/column counts.
- **Rate-limit handling:** on HTTP 429, honour `retry-after` up to 20 s once. Otherwise mark the
  model busy until its `retry-after` and move to the next of `GROQ_FALLBACK_MODELS`
  (gpt-oss-20b: same family, its own free quota of 100 requests a day). When every model is
  busy, reply with the real wait ("try again in about 14 minutes"; "in a minute" for short
  waits) and outcome `rate_limited`.
- **Structured-output failures** (the reply did not fit the requested JSON schema: Groq's 400
  `json_validate_failed`, or LangChain refusing to parse it): the same request moves to the next
  model once, without marking the first busy. If every model tried failed that way,
  `llm.StructuredOutputFailed` is raised and the API answers with a fixed planning message
  (outcome `planning_error`), then `done`. Other errors are not retried. The log line carries
  the category, exception class, provider error code, model and call site only: never the
  provider's body, its `failed_generation`, or any prompt.

Even so, the free tier supports a handful of users: **it is suitable for a portfolio demo
only**. Move to Groq's Developer plan (or another paid model API) before any real public use.

## 3. Architecture

```
Browser /chat ── POST /rag-api/chat (SSE) ──► nginx (frontend container) ──► nyc_crime_rag:8000
                                                                             FastAPI + LangGraph
                                                                                   │
    ┌──────────────────────────────── LangGraph StateGraph (per tab = thread_id) ──┴──────────────┐
    │                                                                                              │
    │  ① plan (LLM) + semantic    ──► ② route (code) ──┬─► compiled_analyst (code: SQL compiler) ─► Postgres (ai_agent)
    │     normalise / follow-up merge                   │        └─ declined ─► sql_analyst (LLM: SQL fallback) ─► Postgres
    │     (code, from the stored plan)                  ├─► graph_analyst  (LLM: Cypher; relationships only) ── MCP ──► Neo4j
    │                                                   ├─► forecast_analyst (code: fixed queries, every area) ─► Postgres
    │                                                   ├─► visit / knowledge (code)
    │                                                   └─► clarify (no data access)
    │                                                                  │
    │   ③ evidence packet (code) → answer (LLM) → validator (code) ──┘ ──► regenerate once / data-only answer
    │                                                                 ──► Vega-Lite assembled in code
    └──────────────────────────────────────────────────────────────────────────────────────────────┘
       checkpoints → Postgres nyc_crime_chat (AsyncPostgresSaver)     traces → Langfuse (OTel)
```

Every specialist is a LangGraph node (subgraph where it has a retry loop). The supervisor is
the planner plus the code router. This keeps "multi-agent" separation of concerns without
paying an LLM call per hand-off.

## 4. Nodes

### ① `plan` (LLM, structured output, then code)

Before the planner model, in order: arithmetic on the forecast shown (`quant.py`), a short
slot reply to a stored forecast request (`forecast_slots.read_reply`), and an **explicit
forecast request** (`forecast_slots.explicit_request`, no model call): one forecast, one
supported crime type, one numbered area resolved by the area lookup's own reference patterns
(`knowledge.lookup.direct_references_in`) and one calendar date or range, read with the same
vocabularies and date reader the planner path uses. Its plan goes through the same
normalisation, `check_plan`, follow-up merge and forecast gate as a planner plan. The turn
metrics record `planner: deterministic | model`.

Since 2026-12-17 the plan also carries structured **semantic fields** (`semantic.SemanticFields`):
`dataset` (complaints | arrests | shootings | demographics | subway | compstat | forecast |
glossary), `metric` (count | trend | ranking | share | rate_per_100k | percent_change |
arrests_per_100_complaints | per_million_riders | forecast), `dimensions`, `time_grain`,
`comparison`, `top_n`, `sort`, `requires_graph_relationships`, fixed-vocabulary filters
(law category, completed, subway premises, role, age group, sex, shooting measure) and
`clarification`. `semantic.normalize()` then applies deterministic rules the model is never
trusted with: shootings and "people shot" go to the shootings dataset, "per capita", "crime
rate", "safest" and "most dangerous" become a population-adjusted rate, "lowest/fewest" sort
ascending, "adjacent/bordering" sets `requires_graph_relationships`, "same period last year" and
"percent change" set the comparison.

**Measure, comparison and ranking compose.** They are separate fields, and the comparison
never overwrites the measure: "the lowest 2024 rates, with the 2023 rate and the percentage
change" stays `metric=rate_per_100k` and adds `comparison=between_periods` and
`include_percent_change=true`, with the ranking kept in `top_n`, `sort` and `ranking_period`
(the year that orders the list: the one named, otherwise the later one). Only a count question
uses the count-change metric `percent_change`. A share or ratio change keeps its measure too;
the compiler declines it instead of answering with counts. These derived fields
(`semantic.DerivedFields`: `include_percent_change`, `ranking_period`, `min_population` (never
below 1,000) and `residential_only`) are set by code from the question, never by the planner.
"Which N neighborhoods/precincts/..." adds the area dimension if the planner left it out.

**Follow-ups** ("what about 2023?", "and robberies?", "same for Brooklyn", "by month") are
merged into the **previous turn's stored plan** (`state.last.semantic`) by
`semantic.merge_follow_up()`: only the fields the message changes are replaced, and when the
places didn't change the previous turn's resolved entities are reused exactly (no
re-resolution). `last` also stores the bound parameters, the dataset version and a result
reference. A follow-up never changes the intent (a forecast after a count is a new request).
Forecast requests keep their own slot state (see *Forecast requests* below).

**Code checks on every plan** (`resolve.check_plan`, before and after the follow-up merge):
relative periods are recomputed in New York time from `config.today_ny()` and clamped to the
latest data date (a window past it is shifted to end there, with a note shown to the user);
crime types must be in the catalog (misspellings are matched to it); borough aliases ("BK",
"the Bronx", "Staten Is") normalise; top-N is capped at 50 and areas at 6; requests about
individuals (names, victims, exact addresses) get the privacy reply. That check is a second line:
`resolve.privacy_request` runs first in `api.chat`, so such a question never reaches the planner
(see *Privacy refusals* in section 6). A plan field that names
anything outside an allowlist is dropped or turned into a clarification. Planner identifiers
never reach SQL: the compiler maps them to fixed column and table names and binds values as
parameters.

Original planner output (still produced, alongside the semantic fields):
Input: the new message plus the last 5 turns of this thread (question, short answer, query
used), as `sql_chatbot` does. Output (JSON schema, Groq structured outputs):
```json
{ "standalone_question": "...",            // follow-ups rewritten ("now by month" → full question)
  "intent": "data | forecast | definition | off_topic | greeting",
  "places": ["Wicker Park"],               // raw mentions, resolved by code
  "time": {"start": "2023-01-01", "end": "2023-12-31", "relative": null},
  "crime_types": ["Theft"], "metric": "count | arrest_rate | trend | ranking | share | other",
  "wants_chart": "auto | yes | no",        // "yes" only if the user asked for one
  "follow_up_of_previous_result": false }
```
Replaces `sql_chatbot`'s separate relevance and contextualize calls (one call instead of two).
Off-topic and greeting questions get a short polite reply in node ③ with no data access.

### ② `route` (code, `semantic.route`)
- Resolve up to 8 places via `knowledge.lookup.resolve_place` (primary + candidates); names
  that don't resolve are tried as buildings/addresses. **Any unresolved place turns the turn
  into a clarification** (never an answer for fewer places than were asked about).
- greeting / off-topic → `none`; a plan with `clarification` → `clarify`; definition →
  `knowledge`; forecast → `forecast`; visit → `visit`.
- Data questions: `graph` **only** when `requires_graph_relationships` and the graph is up;
  otherwise `compiled` (PostgreSQL). The old window rule is gone: Postgres has every year.

### `compiled_analyst` (code, the default data path)
`compiler.compile_plan()` turns the semantic plan into **one parameterised SELECT** (psycopg
`%(pN)s` parameters: no user text is ever spliced into SQL) plus the result's metric semantics:
- counts, rankings (ORDER BY/LIMIT with a deterministic direction) and trends; a single period
  dimension generates its full domain (`generate_series`) so zero periods are real rows and the
  summary knows the domain is complete;
- `rate_per_100k`: 2020 Census residents; areas under 1,000 residents and non-residential
  NTAs (parks, cemeteries, airports, Rikers Island) are excluded from rankings;
- shares (target age group/sex, or by a dimension), period comparisons with percent change,
  arrests per 100 complaints, subway complaints per million riders, CompStat;
- rates compared between periods: per area (each area's count, population and rate for both
  periods, the percent change of the rate; ranked by the ranking period's rate, ties by name,
  LIMIT after both periods are computed) or for one area. Both sides come from one shared helper
  (`comparison_windows`, also used by count changes). An area with no rows in a period the data
  covers is a real zero. A period outside the coverage is NULL. The percent change is NULL when
  the earlier figure is zero or unknown. Rates are never summed or averaged;
- several areas → one labelled block per area (`area` column), at most 6, else clarification;
- periods clamped to 2006-01-01 … latest data; a period with no data → clarification.
**Result-shape contract** (`contract.violations`). Evidence validation checks an answer
against its rows, but it cannot notice rows that answer a smaller question. So every compiled
query's output columns are checked against the plan before they are used:
- each requested dimension is present;
- a rate has population and rate columns;
- a comparison has both period labels, each period's measure (prefixed `earlier_`/`later_`)
  and the percent change;
- an area ranking declares an order column that is in the output;
- column names are unique.

A violation makes the compiler decline the plan, which then goes to the guarded fallback. If
the executed columns ever differ, the turn becomes a controlled `query_error` and no answer is
written.

The LLM SQL fallback is held to the same plan by `contract.fallback_violations`. Model-written
column names vary, so it matches columns by meaning:
- `nta_name` counts as a neighborhood column;
- `rate_2024` counts as a rate column;
- `pct_change` counts as the change column.

A result that fails is never answered. The next attempt is told only the violations. These are
fixed text in the plan's own vocabulary, with no question text, result values or model-written
names. If every attempt fails, the turn ends in a code-written reply, with no model call and
nothing from the rejected rows. A "which five neighborhoods" plan therefore can never be answered with citywide
totals. The log records plan fields and column names only, never the question.
Results are cached by (SQL, parameters, dataset version). A plan the compiler declines goes to
`sql_analyst`, marked `llm_sql` (the long tail). The 45 original eval questions all compile;
CI executes every compiled query on a scratch Postgres and compares it with the eval's
reference SQL.

### `graph_analyst` (LLM, up to 3 attempts; relationship questions only)
Prompt = compact graph schema + conventions (exact names, Title-Case types, `c.year`, latest
date from `Date` nodes, ADJACENT_TO undirected, counts not rates) + resolved places (exact
stored names) + **top-3 retrieved examples** (vector search on the standalone question) + top-2
glossary entries. Output: one Cypher query.
Before execution, a **code guard** rejects write/admin clauses (`CREATE|MERGE|DELETE|SET|REMOVE|
DROP|LOAD CSV|FOREACH|CALL {…} IN TRANSACTIONS`, `CALL` anything but `db.index.*`), and appends
`LIMIT 1000` if a row-returning query has none. Defence in depth: the MCP server is read-only
and Neo4j rejects writes in READ mode (verified in Phase 0). Executed via the MCP tool
`read_neo4j_cypher` (`langchain-mcp-adapters`, streamable HTTP). On a Neo4j error, the error
goes back to the LLM for a corrected query (max 3 attempts → outcome `no_valid_query`). When
the graph's latest date lags the complaint records (`graph_stale`), the answer carries that
caveat; a timeout or an unavailable graph falls back to SQL.

### `sql_analyst` (LLM, up to 3 attempts): fallback only, `sql_chatbot`'s pipeline
- **Same SQL-writing prompt, copied verbatim** (`SYSTEM_PROMPT` in `sql_chatbot/web/.../route.ts`),
  the same user-message layout (schema, earlier SQL in the thread, question, last error) and
  the same validate → `EXPLAIN` → retry loop.
- Runs as `ai_agent` (SELECT-only, `statement_timeout=15s`) on `nyc_crime`. The schema
  is fetched once and cached, like `fetchSchema()`.
- Added in code, not in the prompt: parse with `sqlglot` → exactly one `SELECT`/`WITH` statement,
  else reject; fetch at most 1,000 rows (the prompt says "no LIMIT unless top-N").
- `sql_chatbot` itself stays untouched and live.

### Forecast requests: slots, follow-ups and availability (`forecast_slots.py`)
A forecast needs three slots: a **target** (one of the 12 crime types the studio models
forecast, the Violent / Property / Drug / Weapons rollups, or all reported complaints), an
**area** (borough, precinct, council district, neighborhood, or explicitly citywide) and a
**window** (named, or the next 7 days from today in New York). A defaulted window is resolved,
not missing: the stored state keeps `missing` (what the user must still give, e.g. `["area"]`)
apart from `defaulted` (`["period"]`, filled by the default), and `period_defaulted` makes the
question and the answer's evidence state the dates used.

**Period provenance.** The window comes only from the user's words, never from the planner:
`forecast_slots.explicit_window` reads named dates and ranges ("December 20", "Dec 20-24",
"between Dec 20 and Dec 24, 2026", "2026-12-20", "del 20 al 24 de diciembre", "in March",
"this weekend") and forward windows ("tomorrow", "next week", "the next 10 days", Spanish
forms). Dates the planner writes are discarded for forecasts (production, 2026-12-18: for the
same message the planner sometimes wrote 2026-12-17..12-24, which was then shown as if the user
had chosen it). The slots record `period_source`: `user_explicit` (named in this message),
`follow_up_preserved` (named earlier in this request and kept by a follow-up that changes only
the area or crime type) or `deterministic_default` (the next 7 days, `period_defaulted`,
`defaulted: ["period"]`). A default stays a default across follow-ups (re-anchored to today);
a replayed answer without a recorded provenance is treated as a default. The provenance is in
the evidence packet (`period_source`) and the data-only answer heads a default window
`Period: <dates> (default: the next 7 days; no period was named)`. The data/forecast switch
for "prediction" wording also reads the words (`names_past_period`: a past year, a past named
date, "last year"), not the planner's dates. A slot reply that names a period with a year
("between Dec 20 and Dec 22, 2026") is still read without the planner. The route node's gate checks them before anything runs: a missing area, an
unsupported target (listed with the supported ones; never substituted). How the taxonomy
files it is said: Murder and Kidnapping are counted in Violent, Arson, Fraud, Forgery and
Criminal Trespass in Property; Rape and Sex Crimes are sex offenses, which have no category
forecast (only all reported complaints count them). "The drug / weapons category" selects the
Drug / Weapons rollup; "drugs", "Dangerous Drugs" and "Dangerous Weapons" stay crime types, an unknown or ambiguous area
→ a fixed question, **no model call and no forecast query**. The partly filled request is
stored as structured state (`State.forecast_slots`: plan, resolved places, citywide flag,
refused targets, missing slots, reason, language). A short reply ("murder", "Brooklyn", "next
week", "What about Queens?", "en Brooklyn la próxima semana") is read deterministically
(target words, forward-window words, citywide words, and the rest looked up as one NYC area)
and replaces only the slot it names: **no planner call**, and the conversation's prose is
never re-read. Anything else (a year, "how many", an unknown name) goes to the planner as a
new question, which clears the stored request unless it is a forecast. A follow-up never
switches intent: "what about a murder prediction?" after a count is a new forecast request,
not a merge into the count's plan.

Before answering, availability is classified per source from the forecast tables themselves
(never from the complaint `data_through`): `forecast_not_generated` (no rows, or the target
is not in the table), `outside_forecast_horizon` (the window is past the last forecast day:
the available dates are given), `forecast_pipeline_stale` (no forecast for tomorrow: the
nightly run is behind), `no_matching_forecast` (covered dates, no rows for that area). Each
gets fixed text (outcome `unavailable`, no answer model, never cached) that says it is not a
forecast of zero; "No records matched" is never used for forecasts. A partly covered window
is clamped and labelled (caveat and the `resolved` event). Returned rows, zeros included, are
forecasts and are answered as such. Readiness reports forecast freshness
(`forecast.status`: fresh | stale | unavailable | unknown) without gating on it. Logged facts:
route, `forecast_reason`, `forecast_missing`, `forecast_horizon_days`, `forecast_days_ahead`,
`forecast_slot_reply`, `llm_calls` (no message text, places or crime types).

### `forecast_analyst` (code only, no LLM-written SQL)
Fixed, parameterised queries; the slots fill the parameters. **Every requested area**
is forecast and each row carries an `area` label (citywide only when asked for); more than 6
areas → clarification; areas with no rows are named in a caveat; a period outside the forecast
window is clamped (and said) or answered with the available range. Interval bounds are marked
non-additive. The evidence carries the grain (daily), the bounds (10th-90th percentile per
crime type; none for daily totals or borough / citywide sums), the latest data date the
newest per-crime-type batch was trained on, and, when the user mentions an ML model, a fixed
description of the method from the repo (LightGBM Poisson mean + quantile models per area
type, horizon up to 150 days past the latest data); no performance figures are quoted.
- **Totals** (`predictions`): per area and date range; borough and citywide sum neighborhoods.
- **Per crime type** (`nyc_crime_analytics.studio_area_snapshot`): freshest row
  per (area, target_date, crime_type) via `DISTINCT ON … ORDER BY process_date DESC`, served by
  the existing index `(area_type, target_date, crime_type, process_date DESC)`. Returns
  predicted count with its low–high range.
- Past dates in `predictions` are backtests: "predicted vs actual" questions are possible.

### Quantitative forecast follow-ups (`quant.py`)
What a forecast question asks besides the rows is read from the user's words by code
(`quant.read`), never from the planner and never from a previous answer's prose:

| Part | Read from | Answered from | When it can't be answered |
|---|---|---|---|
| aggregations: total, mean, min, max, number of days | "total", "sum", "mean", "average", "lowest", "highest", "how many days" ("do not add the bounds" is not a request) | the forecast rows' full-precision point values (`predicted_exact`), `math.fsum` in Python | "could not be computed and checked" (never a guess) |
| weekly interval | "weekly interval", "range for the total", ... | nothing: fixed text | always: *"A statistically valid weekly interval is not available. Daily interval bounds cannot be added to create one."* |
| lineage | "model name/version", "issue time", "training cutoff", "horizon", "commit" | `forecast_issued` ⋈ `forecast_model_run`, matched per row on (target date, training cutoff) **and** the issued point value equal to the one shown | "not recorded" per field, with the reason (ledger unreadable, summed forecasts, no matching row) |
| evaluation | "MAE", "WAPE", "bias", "coverage", "out-of-sample", "accuracy", ... | `forecast_evaluation` (predictor `model`) ⋈ its run, the closest slice in a fixed order | *"No finalized matching evaluation is available yet."*; n < 30: insufficient evidence, no metrics |

**Arithmetic follow-up.** A message is arithmetic on the forecast shown only when it asks for
an aggregation, points back at the rows shown (it mentions forecasts, or "those" / "these" /
"them" stand alone or before days, values, numbers, figures or rows) and names no dates, past
period or year. It then re-runs the stored typed forecast request (area, crime type, dates
and period source exactly as committed; no planner call). With no committed forecast, a
message that mentions forecasts gets a clarification (fixed text, no query, the committed
slots kept); anything else ("the total last month", "the average of these neighborhoods",
"the total of those robberies in 2024") is an ordinary question for the planner. The rows may have been
refreshed by the nightly batch since the previous answer: the figures are always computed
from the rows shown with them.

**Why daily bounds are never summed.** `low`/`high` are the 10th and 90th percentiles of each
day's forecast distribution. Quantiles are not additive: the sum of seven 10th percentiles is
not the 10th percentile of the weekly total (it is far too wide when days are independent,
and still wrong when they are correlated). A valid weekly interval needs the joint
distribution, which the models don't produce, so none is built.

**Derived evidence and its check.** Each result is typed: operation, source field (a point
column only: `predicted` / `predicted_crimes`), source row ids and dates, n, the unrounded
value, the display value (2 decimals) and the unit. `quant.verify` recomputes the formula from
the source values, checks every source value against the row shown (same date, rounds to the
displayed cell), refuses any bound column and checks the display rounding. Derived figures go
in `Evidence.derived` (not `extra`, whose numbers are claim-free context) and in the packet as
`derived_figures`; the writer may cite one only with a `derived` claim, which is re-verified,
and the summary's total/average of the rounded point column is removed so there is one total.
The answer text for the parts is built by code after the validated answer; the writer is
told not to restate them.

**Lineage rules.** Only rows the ledger holds for the exact forecast shown count (the ledger
keeps the first forecast issued from each data cutoff; a later nightly retrain from the same
cutoff can change the served value, which then has no lineage). Issue time is
`forecast_created_at`, never inferred from dates; the code commit is the one stored on the
model run, never the deployed one. Borough, citywide and daily-total forecasts are sums with
no per-row ledger record: "not recorded".

**Evaluation rules.** Finalized issued-forecast outcomes only (forecasts compared with counts
NYPD published later), distinguished from a training holdout. Slice order: crime type × area
(all horizons) → crime type × all areas × the horizon bucket of the forecast shown (or all
horizons when it spans two buckets) → crime type × all areas → all crime types × area. A
closest slice is named as such, with the evaluation date, outcome data version, forecast days
and the evaluated model run (said when it is not the run that issued the forecast). n < 30 is
insufficient evidence; coverage with fewer than 30 ranged days likewise; WAPE without actuals is
"not recorded"; nothing missing becomes zero; no single metric is called accuracy.

**Parts and outcomes.** The `done` event carries `parts` (forecast, aggregations,
weekly_interval, lineage, evaluation: enumerated values only). A forecast with an unavailable
part is still answered, with that part typed. Answers with lineage or evaluation are never
cached (the ledger changes without a new dataset version), nor are answers with an
unavailable part.

**Not supported.** Arithmetic other than the five operations, arithmetic across different
forecasts or turns, arithmetic on historical counts, weekly intervals, and lineage or
evaluation for borough/citywide sums. The planner schema still has no field for these parts:
they are read from the words, which covers the phrasings in the tests and offline cases, not
every phrasing.

### `knowledge` (code)
Vector search (TEI, with the bge query prefix) over `GlossaryEntry` (top 3) and `AreaProfile`
(resolved place first, otherwise top 2). Used alone for definition questions and as context for
the others.

### Scope preservation (`scope.py`, code only)

A place or location limit in the question must still be there in the query that ran. The rules
read the user's own words, not only the planner's version of them:

1. **Plan** (`reconcile`): a precinct, borough, neighborhood, council district or subway limit
   the planner dropped is put back. A limit the data tools cannot apply gets a question instead.
2. **Follow-ups** (`follow_up`, `missing_reference`): earlier limits stay until the user changes them.
3. **Query** (`executed_sql`, `check_turn`): the executed SQL is parsed and every read of the data
   must carry the requested areas and the subway limit. This covers compiled SQL, model-written
   SQL and graph queries. A filter counts only for the table or node it applies to: one on an
   unrelated joined table, on one side of an `OR`, in one `UNION` branch, or on a constant named
   like an area limits nothing. Several statements, and shapes the reader does not follow, count
   as unconfirmed.
4. **Answer** (`answer_problems`): a figure may not be given to an area the query did not cover.
   Data-only answers state "Area: citywide" when they are citywide.
5. **Cache** (`replayable`): a stored answer is replayed only if it passes the same checks.

When a check fails, the reply says what could not be confirmed and shows no figure, table or
query. Unsupported today, so the chat asks: exclusions, "near" an area or the subway, public transit in
general, named stations, kinds of place other than the subway, parts of a borough, other kinds of
district, ZIP codes, streets, and an area beside the citywide figure. Not covered by these checks:
wrong periods, crime types or measures. `SCOPE_CHECK=off` turns the checks off for an emergency.

### ③ `answer` (evidence → LLM → validator)

**Forecasts are the exception** (since 2026-12-19): an answered forecast is written by code
from its typed rows (`forecast_answer.compose`) and checked by the validator below, with
validation status `code_built` (not cached, like data-only answers). The answer model writes a
forecast answer only when that is unavailable: a Spanish forecast, or a code-built text that
failed its own check (logged by problem kind).

Code first builds an **evidence packet** (`evidence.Evidence`): dataset and data version,
resolved entities, the exact period, the query and its bound parameters, ≤30 result rows plus
the row count and truncation flag, each column's metric semantics, the exact summary
(`metrics.summarize`) and the caveats (rates are not risk; victims published through 2024;
year-to-date; stale graph; clamped forecasts). The model writes the answer **from the packet
only and does no arithmetic**.

The packet gives every result a `query_id` (a hash of the SQL and its parameters) and every
row a `row_id`. The writer returns the answer, a line `<<<META>>>` and one line of JSON:
`{"claims": [...], "chart": ...}`. Each claim has a type (`metric_value`, `rate`, `share`,
`change`, `ranking`, `comparison`, `forecast`, `period`) and evidence references
`{query_id, row_id, column}`. `claims.check_claims()` then verifies each claim against the cell
it names:

- the value at the precision written;
- the unit family (count, per 100k, per million riders, per 100 complaints, percent);
- the row's dimensions (area, crime type, period);
- for rates, the numerator and denominator;
- for rankings, the order, ties and whether the list was truncated;
- for comparisons, the direction and magnitude;
- for forecasts, which bound;
- for periods, the dates;
- for two periods side by side (`earlier_*` / `later_*` columns labelled by `earlier_period` /
  `later_period`), that each figure is given its own period only: an earlier figure's "year" or
  period label must be the earlier one, and a figure of both periods (population, percent
  change) takes no year. In the prose, a one-period figure may not sit in a clause that names
  only the other period's year.

A population figure takes the unit "residents" (or "people", "persons", "inhabitants"), only
on a population column. A negative change quoted without its minus sign must sit in a sentence
that says it fell (any percent-change column, whatever its claim type); U+2212 is a minus sign.
A whole number beside a row label in an ordered result counts as that row's rank only if it is
that row's position.

When a written answer fails, setting `ANSWER_DIAGNOSTICS=true` logs a fingerprint per attempt
(`diagnostics.py`): rule IDs, claim structure (type, result column, its period side, dimension
key names, unit family), each rejected number's kind and the evidence cell it equals (row index
and column), and the contract parse stage. It never holds text, values, labels, SQL or
addresses, and it is off by default.

The evidence packet of a comparison carries both windows (`comparison_periods`, from the same
normalized-plan logic the compiler uses), and the data-only answer heads such a result
`Comparison: <earlier window> vs. <later window>` instead of a single `Period:`.

Then `evidence.validate_answer()` binds the prose to the checked claims. Every number in the
text must be a checked claim's value, or come from the question or packet context (the period,
parameters, row labels, fixed caveats). There is no blanket allowance for small numbers or
unit-sized numbers: a forecast of 4, or of 0 (also spelled "zero"), needs a claim on its cell.
Non-result numbers pass only by structure: a correct rank beside its row in an ordered result,
a numbered list marker (markers counting 1, 2, 3, ...; beside a row of an ordered result it is
a rank and must be right), a unit denominator inside a unit expression ("per 100,000
residents", "per 1 million riders", "arrests per 100 complaints"), and a row count said as
one ("6 rows"), and a day count equal to the evidence period's length ("over the 8 days").
Dates are single tokens whether written as ISO dates or in words ("December 17", "Dec 17,
2026", "17 de diciembre"): their day numbers are not figures. A row figure whose clause names a
single date (not a range such as the forecast period) must name its own row's date, so "51.9
on December 19" for the December 17 row is rejected (`wrong_row`). A date dimension written in
words passes only if it is exactly the row's date. Count units may carry qualifiers that do not
change what is counted ("reported", "expected", "predicted", or the row's own crime type:
"violent complaints" on a Violent row, never "robbery complaints"); "per day" only on one row
of a daily result, never on a total. Forecast rows are labelled with catalog names (Violent,
not the studio code `violent_count`), so a claim can name the crime type the user asked about.
A sentence that names one row while
quoting another row's number is flagged `wrong_row`, and a truncated result must say so.
Boroughs and crime types must be in the evidence. "Safe/safer/safest/dangerous", probabilities
of victimisation, individual risk and causal claims are rejected. On failure the answer is regenerated once with the violations
listed; if that fails too, a **data-only answer** assembled by code is sent. Only then is the
text streamed to the page (in small chunks), with the validation status in the turn's state.
Clarifications are sent without any model call. Then a small JSON tail:
```json
{ "chart": null | {"mark": "bar|line|area|point|rect|arc", "x": "month", "y": "thefts",
                   "color": "community_area", "title": "...", "x_type": "temporal|ordinal|quantitative|nominal"} }
```
The **chart agent's decision** ("is a chart useful?": a trend, comparison or distribution, ≥3
points, not a single number) lives in this call's instructions. Code then **assembles the
Vega-Lite spec** from that encoding plus the actual result rows, validates field names against
the columns, and drops the chart if anything doesn't match. Histograms use `bin: true` on a
numeric x. Charts reuse the dashboard's palette and dark theme.

## 5. State & memory
- `thread_id` = random UUID per conversation, created by the page. The page keeps each
  conversation (id, title, transcript) in `localStorage` and lists them in a sidebar; it drops
  one 24 h after its last message (matching the server expiry below) or when the visitor deletes
  it. Deleting only removes the browser copy: the server checkpoint expires on its own and
  Langfuse traces are kept. Follow-up suggestions were removed (2026-12-09).
- LangGraph `AsyncPostgresSaver` on DB `nyc_crime_chat` (role `chat_checkpointer`, URI from
  Vault). State per thread: turns (question, standalone question, route, query, row count,
  short answer), the last result rows (capped at 200) and **`last`**: the previous answered
  turn's structured plan, resolved entities, query, bound parameters, dataset version and a
  result reference, which follow-ups modify deterministically.
- **Which outcomes commit state.** Durable fields are `turns`, `last` and `forecast_slots`;
  everything else is per run. Nodes before `answer` only propose (`turn_slots`, `plan`,
  `places`, ...). The `answer` node commits:

  | Turn ends with | `forecast_slots` | `last` | `turns` |
  |---|---|---|---|
  | `answered` (validated, regenerated or data-only answer) | the turn's slots | the turn's plan, entities, query (data / forecast / visit) | + this turn |
  | `clarify` (incl. a pending forecast request), `unavailable`, `off_topic` | the turn's slots (a pending request is typed state; a non-forecast question clears them) | unchanged | + this turn |
  | `query_error`, `no_valid_query` (a typed message was shown) | unchanged | unchanged | unchanged |
  | planning error, query exception, answer-model error, validator crash, rate limit, cancellation, any exception | unchanged | unchanged | unchanged |

  **A turn that does not commit is not stored at all** (since 2026-12-19). LangGraph writes
  checkpoint rows as the run goes (the message, the plan, places, slots, and for a failed step
  an `__error__` write that can carry an exception's text). The API records the thread's
  checkpoint keys before the run and, unless the outcome is one of the committing outcomes
  above, deletes in one transaction exactly the rows the run added (shielded, so a cancelled
  turn is discarded too). `chat_threads.last_seen` is touched only by a committed turn. The
  error event is still sent to the page. `tests/test_turn_state_postgres.py` compares every
  row of `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `chat_threads` and
  `chat_cache` as text before and after each failure on the real saver. A data-only
  answer commits because what the user sees is the code-built, checked rows of the new plan.
  Privacy refusals never reach the graph and store nothing.
- **Caches** (`answer_cache.py`, table `chat_cache`): query results by (SQL, parameters,
  dataset version); plans by (normalised question, New York date, dataset, prompt and model
  versions) → plan hash; answers by (plan hash, dataset, prompt and model versions). Only
  answers that passed validation are stored, only a conversation's first question is replayed,
  and no entry holds the question text or coordinates. A new data load, a prompt change or a
  model change invalidates entries by key. The legacy `answer_cache` table is no longer
  written (kept, pruned).
- **Expiry (24 h):** the service keeps `chat_threads(thread_id, last_seen)`; a background task
  every 15 min calls the checkpointer's `adelete_thread` for threads idle more than 24 h.
- Langfuse traces are kept independently of chat memory (that's the point of tracing).

## 6. API (contract for Phase 3)
`POST /rag-api/chat` → `text/event-stream`. Body: `{message (≤1000 chars), thread_id, user_id?}`.
Events, in order:
| event | data |
|---|---|
| `status` | `{"step": "planning" \| "searching_graph" \| "querying_sql" \| "forecasting" \| "writing"}` |
| `token` | answer text delta |
| `table` | `{"columns": [...], "rows": [...≤1000], "truncated": bool}` |
| `chart` | Vega-Lite spec (data inlined) |
| `query` | `{"language": "cypher" \| "sql" \| "forecast", "text": "...", "source": "graph" \| "sql" \| "forecast"}` |
| `guardrail` | `{"rule": "privacy", "action": "refused"}` (privacy refusals only) |
| `done` | `{"trace_id", "outcome", "data_through": "2026-11-27", "route", "validation", "parts", "llm_calls"}` |
| `error` | `{"message", "outcome"}` |

Every stream ends with `done`, after an `error` event when the turn failed. Typed endings:
`clarify`, `unavailable` (forecast not generated / outside the horizon / stale / no rows),
`query_error` (query rejected by the contract), `rate_limited` (error event with
`retry_after`), `busy`, `refused`, and `error` for anything unexpected (fixed text: nothing from
the exception, SQL or model output reaches the user). Partial answers are `answered` with
`parts` saying which part is unavailable (`evaluation: unavailable | insufficient_evidence`,
`lineage: not_recorded | partial`, `weekly_interval: unavailable_by_design`). A validation
fallback is `answered` with `validation: data_only`. The log line for an `error` names its kind
(`model_error`: provider error or a reply the schema refused; `query_error`;
`internal_error`), the exception type and the code location, never its message.

**Privacy refusals** are deterministic and model independent. `api.chat` checks the message with
`resolve.privacy_request` (named people, where someone lives, a person's address, phone or home,
follow-ups such as "their names", exact coordinates; English and Spanish) before reserving
capacity, reading the answer cache, the data context or the conversation, and before any
model. The stream is code-built: `status` (`planning`), `guardrail`, the fixed reply as `token`
events (Spanish for a Spanish question), then `done` with `outcome: "refused"`,
`route: "privacy"`, `validation: "guardrail"`, `llm_calls: 0`, `models: []`. They use no model
quota and work when every model is rate limited, at capacity or while draining. Nothing is
stored (no cache entry, no conversation turn) and the log line has the outcome only, never the
question. Aggregate questions (victim ages, suspect descriptions, counts by area, places named
after people) are not refused (`tests/test_privacy_refusal.py`).

`outcome` adds `clarify` (the assistant asked a question back), `refused` (privacy) and `busy`. Comment lines
(`: ping`) are sent every 15 s while a turn is working (heartbeats for proxies); clients ignore
them. **Backpressure:** `503` + `Retry-After` when the service is at capacity
(`max_active_turns` running + `max_waiting_turns` queued) or draining for shutdown; `429` +
`Retry-After` when the same conversation already has a turn running and one waiting. In front,
nginx answers its request-rate limits (3 questions a minute per visitor, 40 for everyone) with
`429` + `Retry-After: 60` and a JSON `detail`, and more than 24 open streams with `503` +
`Retry-After: 30`. Clients should wait at least `Retry-After` seconds before retrying; the
website says how long. A client that disconnects stops receiving events, but its turn finishes so the conversation is saved.

`POST /rag-api/feedback` `{trace_id, value: 1|0, comment?}` → Langfuse score `user_feedback`
(one score per trace, updatable, exactly like `sql_chatbot`'s `/api/feedback`).
`GET /rag-api/health` → checks Neo4j/MCP, Postgres, TEI and the checkpointer (200 while
Postgres and the memory answer; the container healthcheck). `GET /rag-api/health/live` →
process liveness, no dependencies. `GET /rag-api/health/ready` → 200 only when Postgres, the
memory, the model quota, the queue and acceptance of new turns are all OK; also reports graph
health and freshness (lag in days), whether Postgres and Neo4j hold the same data version,
embeddings, capacity and running tasks, and forecast freshness (`forecast`: status, last
forecast day, days ahead, model data date), which is reported but never fails readiness.

## 7. Observability (Langfuse, mirroring `sql_chatbot`)
- One trace per question, name `chat`; `session_id` = `thread_id`; `user_id` = optional
  anonymous browser id (Q3); metadata: model, route, release (git sha).
- Child observations: `plan`, `route`, `retrieve-examples`, `generate-cypher|sql` (generations
  with token usage and attempt number), `validate-*` (as guardrail), `run-query` (as tool: row
  count + 10-row sample), `forecast`, `answer`.
- **Outcome** on the trace: `answered | off_topic | no_valid_query | query_error | rate_limited |
  db_unavailable | error`, filterable in Langfuse.
- SDK: `langfuse` (v5, OTel) with the LangChain/LangGraph callback; flush on shutdown (SIGTERM),
  as `sql_chatbot` does.
- **Per-stage logs** (`observability.py`): one JSON line per question with the duration,
  outcome and run count of each stage (planner, entity_resolution, retrieval,
  query_compilation, query_execution, answer_generation, validation), the route, cache hits,
  follow-up, validation status, LLM call count and dataset version. Never the question,
  prompts, parameters, coordinates or secrets; error messages are passed through `redact()`
  (quoted literals, coordinates and URL queries removed).

## 8. Safety
- Input: ≤1,000 chars, control characters stripped; the message is data for the planner, which
  is instructed to ignore instructions inside it. Off-topic, write requests and prompt-change
  attempts → polite refusal.
- Query safety in layers: code guards (above) → read-only credentials (`ai_agent`, MCP
  read-only) → engine enforcement (Neo4j READ mode, Postgres permissions) → timeouts (15 s SQL,
  20 s Cypher).
- Output: Markdown rendered with no raw HTML in the browser; chart specs built by code only.
- Responsible use: the answer prompt refuses to profile individuals or addresses beyond block
  level, and keeps the "reported ≠ actual" and "counts, not rates" caveats. The answer
  validator (section 4 ③) enforces the wording rules in code: no safe/dangerous labels, no
  probabilities of victimisation, no individual risk and no causal claims. Compiled SQL never
  selects coordinates, and `strip_locations` removes them from any result.
- The page states that questions are processed by Groq and logged for quality (Langfuse).

## 9. Deployment
- New image `nyc-crime-rag` from `rag/Dockerfile` (Python 3.12 slim, uv), container
  `nyc_crime_rag`, added to `backend/docker-compose.yml` next to backend and frontend.
  Networks: `data-infra-network` (Neo4j, MCP, TEI, Postgres) and `observability-network`
  (Langfuse). Secrets: `env_file: docker/vault/rendered/rag.env`. No host port.
- nginx (frontend image): `location /rag-api/` → `nyc_crime_rag:8000`, `proxy_buffering off`,
  `proxy_read_timeout 300s` (replaces the commented `/chat/` block); `/chat` is a React route.
- MCP server change: raise `NEO4J_RESPONSE_TOKEN_LIMIT` (3000 → ~40000). Its output goes to our
  code, not straight to the LLM, and charts need complete series (e.g. 365 daily points). Our
  code caps what the LLM sees.

## 10. Testing
- Unit: router, Cypher guard, SQL guard (sqlglot), chart assembly, forecast mapping, lookup,
  SSE framing, thread expiry; semantic normalisation and routing for all 45 original eval
  questions; the compiler (parameters only, no coordinates, clamping, clarifications); metric
  summaries (the June-August average, missing months, rates, shares, bounds, truncation);
  the evidence validator; multi-turn follow-ups; multi-area forecasts; the validate →
  regenerate → data-only loop; capacity, locks, the SSE channel, 429/503 with Retry-After,
  liveness/readiness; cache keys and invalidation; log redaction; a two-turn run of the whole
  graph with fakes.
- Claims (`tests/test_claims.py`): wrong row, wrong unit, rate parts, reversed rankings, ties,
  truncated rankings, comparisons, periods, forecast bounds, unsupported claim types, extra keys.
  Resolution (`tests/test_resolve.py`): relative periods in New York time, aliases,
  misspellings, ambiguity, privacy, Spanish.
- Scope (`tests/test_scope.py`, `test_scope_flow.py`, `test_scope_bypass.py`): limits kept, restored or questioned;
  queries and answers with a filter removed are refused; citywide questions still pass.
- **Offline eval** (243 deterministic cases, CI): see [EVALS.md](EVALS.md).
- **Load and failure tests** (`loadtest/`, the real API with a fake model): overload,
  isolation, disconnects, model 429/timeouts, readiness, graceful shutdown. A short invariant
  check runs in CI. See [loadtest/README.md](loadtest/README.md).
- **Compiled SQL on PostgreSQL** (`tests/test_compiled_sql_postgres.py`, needs
  `RAG_TEST_PG_DSN`; CI provides a scratch database): every compiled eval query is executed on
  synthetic data and compared with the eval's reference SQL. No model quota is used.
- **Answer-accuracy eval** (`evals/`, 72 cases): run against the live stack through the chat
  API; scores accuracy plus routing, entities, executable rate, semantic, numeric, follow-up,
  privacy, language and truncation rates, p50/p95 latency and LLM calls. Run manually or by
  the scheduled `Chat eval` workflow on a self-hosted runner (never on pull requests); the
  deploy workflow can gate on its latest result. Plus the existing `eval_retrieval.py`.

## 11. Build order (Phase 2)
1. Service skeleton: FastAPI, settings from env, health, Dockerfile, compose, nginx route.
2. Tools: MCP client, SQL runner + guards, forecast queries, knowledge retrieval, lookup.
3. Nodes + graph: plan, route, graph_analyst, sql_analyst, forecast, knowledge, answer.
4. Memory: checkpointer + 24 h expiry. 5. Langfuse tracing + feedback. 6. SSE API.
7. Tests + a first eval run; then hand over to Phase 3 (the page).
