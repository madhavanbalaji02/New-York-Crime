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

Sections below are the original design text with Chicago names updated where they matter.

## 1. Decisions already made (not reopened here)

Neo4j GraphRAG over a rolling 5-full-years window (2021-01-01 onward in 2026), with the graph
agent reaching Neo4j **through the MCP server**. Questions touching any earlier date go
**whole** to SQL with `sql_chatbot`'s SQL prompt. Forecasts are read from Postgres. LLM: Groq
`openai/gpt-oss-120b`, same key as `sql_chatbot`. Charts are Vega-Lite specs rendered in the
browser, with data attached by the backend, never typed by the LLM. Memory is per browser tab,
expiring after 24 h of inactivity. Tracing mirrors `sql_chatbot`, in the new Langfuse project
`nyc_crime_project`. Public, no rate limits for now. Local embeddings (bge-base, TEI).
Place names are resolved by lookup first.

## 2. The constraint that shapes everything: Groq's free-tier budget

Groq's published free-tier limits for `openai/gpt-oss-120b` are **30 requests/min, 1K
requests/day, 8K tokens/min, 200K tokens/day**, per organisation, so **shared with the live
text2sql bot**. A naive multi-agent turn (supervisor, then a specialist with the schema, then
a chart agent, then an answer writer, with reasoning tokens) is 8–12K tokens, i.e. **under one
question per minute and ~20 a day** for both bots combined.

Design response, regardless of plan:
- **At most 3 LLM calls per question** on the common path (plan → write query → answer), and
  only 2 for definition/forecast questions. Routing, place-name resolution, retrieval, query
  validation, chart *assembly* and window checks are **code, not LLM calls**.
- Compact prompts: a hand-written graph schema (~600 tokens) instead of the raw
  `get_neo4j_schema` dump; the top 3 retrieved examples, not 32.
- `reasoning_effort`: `low` for planning and answering, `medium` for query writing.
- The LLM never sees full result sets: at most 30 rows plus row/column counts.
- **Rate-limit handling:** on HTTP 429, honour `retry-after` up to 20 s once. Otherwise mark the
  model busy until its `retry-after` and move to the next of `GROQ_FALLBACK_MODELS`
  (gpt-oss-20b: same family, its own free quota of 100 requests a day). When every model is
  busy, reply with the real wait ("try again in about 14 minutes"; "in a minute" for short
  waits) and outcome `rate_limited`.

Even so, the free tier supports a handful of users. **Recommendation: move to Groq's Developer
plan before the page is announced publicly** (see question Q1).

## 3. Architecture

```
Browser /chat ── POST /rag-api/chat (SSE) ──► nginx (frontend container) ──► nyc_crime_rag:8000
                                                                             FastAPI + LangGraph
                                                                                   │
    ┌──────────────────────────────── LangGraph StateGraph (per tab = thread_id) ──┴──────────────┐
    │                                                                                              │
    │  ① contextualize+plan (LLM)  ──► ② route (code) ──┬─► graph_analyst  (LLM: Cypher) ── MCP ──► Neo4j
    │     intent, places, time range,                   ├─► sql_analyst    (LLM: SQL, sql_chatbot prompt) ─► Postgres (ai_agent)
    │     crime types, metric, chart need               ├─► forecast_analyst (code: fixed queries) ─► Postgres
    │                                                   └─► knowledge       (code: vector search) ──► Neo4j (TEI embeddings)
    │                                                                  │
    │                                       ③ answer + chart spec (LLM) ┘ ──► Vega-Lite assembled in code
    └──────────────────────────────────────────────────────────────────────────────────────────────┘
       checkpoints → Postgres nyc_crime_chat (AsyncPostgresSaver)     traces → Langfuse (OTel)
```

Every specialist is a LangGraph node (subgraph where it has a retry loop). The supervisor is
the planner plus the code router. This keeps "multi-agent" separation of concerns without
paying an LLM call per hand-off.

## 4. Nodes

### ① `plan` (LLM, structured output)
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

### ② `route` (code)
- Resolve every place via `knowledge.lookup.resolve_place` (primary + candidates). Unresolved
  places make the answer say so instead of guessing.
- **Window rule:** if any part of `time` is before `window_start` (Jan 1 of the current
  New York year − GRAPH_WINDOW_YEARS), use `sql_analyst` for the whole question; otherwise `graph_analyst`. No
  time given → the graph, latest data.
- `forecast` → `forecast_analyst`; `definition` → `knowledge`.
- **Fallback:** if Neo4j or MCP is unhealthy, data questions go to `sql_analyst` (Postgres has
  every year), and the answer carries no visible difference except the query language.

### `graph_analyst` (LLM, up to 3 attempts)
Prompt = compact graph schema + conventions (exact names, Title-Case types, `c.year`, latest
date from `Date` nodes, ADJACENT_TO undirected, counts not rates) + resolved places (exact
stored names) + **top-3 retrieved examples** (vector search on the standalone question) + top-2
glossary entries. Output: one Cypher query.
Before execution, a **code guard** rejects write/admin clauses (`CREATE|MERGE|DELETE|SET|REMOVE|
DROP|LOAD CSV|FOREACH|CALL {…} IN TRANSACTIONS`, `CALL` anything but `db.index.*`), and appends
`LIMIT 1000` if a row-returning query has none. Defence in depth: the MCP server is read-only
and Neo4j rejects writes in READ mode (verified in Phase 0). Executed via the MCP tool
`read_neo4j_cypher` (`langchain-mcp-adapters`, streamable HTTP). On a Neo4j error, the error
goes back to the LLM for a corrected query (max 3 attempts → outcome `no_valid_query`).

### `sql_analyst` (LLM, up to 3 attempts): `sql_chatbot`'s pipeline, ported to Python
- **Same SQL-writing prompt, copied verbatim** (`SYSTEM_PROMPT` in `sql_chatbot/web/.../route.ts`),
  the same user-message layout (schema, earlier SQL in the thread, question, last error) and
  the same validate → `EXPLAIN` → retry loop.
- Runs as `ai_agent` (SELECT-only, `statement_timeout=15s`) on `nyc_crime`. The schema
  is fetched once and cached, like `fetchSchema()`.
- Added in code, not in the prompt: parse with `sqlglot` → exactly one `SELECT`/`WITH` statement,
  else reject; fetch at most 1,000 rows (the prompt says "no LIMIT unless top-N").
- `sql_chatbot` itself stays untouched and live.

### `forecast_analyst` (code only, no LLM-written SQL)
Fixed, parameterised queries; the planner's fields fill the parameters:
- **Totals** (`predictions`): per area and date range; borough and citywide sum neighborhoods.
- **Per crime type** (`nyc_crime_analytics.studio_area_snapshot`): freshest row
  per (area, target_date, crime_type) via `DISTINCT ON … ORDER BY process_date DESC`, served by
  the existing index `(area_type, target_date, crime_type, process_date DESC)`. Returns
  predicted count with its low–high range.
- Past dates in `predictions` are backtests: "predicted vs actual" questions are possible.

### `knowledge` (code)
Vector search (TEI, with the bge query prefix) over `GlossaryEntry` (top 3) and `AreaProfile`
(resolved place first, otherwise top 2). Used alone for definition questions and as context for
the others.

### ③ `answer` (LLM, streamed)
Input: standalone question, what was run (Cypher/SQL or forecast parameters), ≤30 result rows +
counts, relevant glossary caveats, resolved places, latest data date. Output, streamed: the
answer text (states the period used, "year-to-date", per-victim homicides, counts-not-rates,
etc. when relevant). Then a small JSON tail:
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
  short answer) plus the **last result rows (capped)**, so "chart that by month" and "only
  arrests" can reuse or modify the previous query.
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
| `done` | `{"trace_id", "outcome", "data_through": "2026-11-27"}` |
| `error` | `{"message", "outcome"}` |

`POST /rag-api/feedback` `{trace_id, value: 1|0, comment?}` → Langfuse score `user_feedback`
(one score per trace, updatable, exactly like `sql_chatbot`'s `/api/feedback`).
`GET /rag-api/health` → checks Neo4j/MCP, Postgres, TEI and the checkpointer.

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

## 8. Safety
- Input: ≤1,000 chars, control characters stripped; the message is data for the planner, which
  is instructed to ignore instructions inside it. Off-topic, write requests and prompt-change
  attempts → polite refusal.
- Query safety in layers: code guards (above) → read-only credentials (`ai_agent`, MCP
  read-only) → engine enforcement (Neo4j READ mode, Postgres permissions) → timeouts (15 s SQL,
  20 s Cypher).
- Output: Markdown rendered with no raw HTML in the browser; chart specs built by code only.
- Responsible use: the answer prompt refuses to profile individuals or addresses beyond block
  level, and keeps the "reported ≠ actual" and "counts, not rates" caveats.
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
- Unit: window router, Cypher guard, SQL guard (sqlglot), chart assembly, forecast mapping,
  lookup, SSE framing, thread expiry.
- Integration against the real stack (Neo4j, MCP, TEI, Postgres; Groq mocked where possible).
- **Answer-accuracy eval** (Phase 4 gate): ~40 questions with ground truth computed by SQL
  (graph and pre-window), run end to end, scored for the number in the answer. Plus the
  existing `eval_retrieval.py`.

## 11. Build order (Phase 2)
1. Service skeleton: FastAPI, settings from env, health, Dockerfile, compose, nginx route.
2. Tools: MCP client, SQL runner + guards, forecast queries, knowledge retrieval, lookup.
3. Nodes + graph: plan, route, graph_analyst, sql_analyst, forecast, knowledge, answer.
4. Memory: checkpointer + 24 h expiry. 5. Langfuse tracing + feedback. 6. SSE API.
7. Tests + a first eval run; then hand over to Phase 3 (the page).
