# NYC Crime

**Live: [nyccrime.fyi](https://nyccrime.fyi)** ·
[Technical case study](https://nyccrime.fyi/case-study) ·
[Model evaluation](https://nyccrime.fyi/case-study#evaluation) ·
[Responsible use](https://nyccrime.fyi/case-study#responsible-use)

[![The forecast page on nyccrime.fyi](docs/screenshots/forecast.png)](https://nyccrime.fyi)

**NYC Crime is a publicly deployed data and forecasting platform for exploring NYPD-reported
complaints.** It combines historical analytics, seven-day aggregate forecasts with documented
uncertainty, address-to-area lookup and an evidence-validated assistant. It predicts reported
complaint counts, not individual incidents, personal risk or neighborhood safety.

Built end to end on NYPD open data: an Airflow + Spark + Iceberg pipeline, LightGBM forecasts,
a FastAPI backend, a LangGraph assistant, and a React site served from Cloudflare.

Built by **Madhavan Balaji** ([portfolio](https://madhavanbalaji.com) ·
[LinkedIn](https://www.linkedin.com/in/madhavanbalaji/)).

> **Credit.** This project is inspired by Vigneshwarr's **Chicago Crime Project**
> ([live site](https://chicagocrimeproject.vigneshwarr.com/) ·
> [source code](https://github.com/Vigneshwarr3/chicago_crime_project)). Seeing his work is
> what made me want to build the same idea for New York City. I followed its architecture,
> pages and chat assistant design, rebuilt them on NYPD open data, and added the Airflow,
> Spark and Iceberg pipeline, the data-quality gate, per-crime-type forecasts with likely
> ranges, the baseline evaluation and the Cloudflare deployment. Thank you, Vigneshwarr.

## What it does

- **Forecasts**: forecasts of reported complaint counts per day for the week ahead, per
  neighborhood, precinct and council district, in total and for 12 crime types. Forecasts
  for single areas have a daily range that targets 80% coverage (by crime type for neighborhoods,
  comparatively wide and experimental). Citywide totals are experimental point forecasts without
  a range.
- **Your area**: an address's neighborhood and precinct, its crime per resident against the
  city, history and forecast.
- **Analytics, Shootings, Subway**: when crime happens, arrests against complaints,
  demographics as recorded, shootings since 2006, crime per million subway riders.
- **Chat**: plain-English questions answered from the database, with the data and query
  behind every answer.

| Analytics | Chat |
|---|---|
| ![Analytics page, dark theme](docs/screenshots/analytics.png) | ![A chat answer](docs/screenshots/chat.png) |

## Architecture

```mermaid
flowchart TD
    src["NYC Open Data<br/>NYPD complaints, arrests, shootings<br/>boundaries · MTA · Census"]
    web["React site on Cloudflare Workers"]
    subgraph host ["Docker host: no open ports, reached through a Cloudflare Tunnel"]
        subgraph pipe ["Airflow: daily check for a new quarterly release"]
            bronze["MinIO: bronze"] --> gold["Spark on Iceberg: silver + gold"]
            gold --> dq{"Data-quality gate"}
            dq --> ml["LightGBM forecasts, versioned in MLflow"]
        end
        pg[("PostgreSQL")]
        neo[("Neo4j: crimes + area borders")]
        api["FastAPI · /api"]
        chat["Chat: LangGraph + Groq · /rag-api"]
        dq --> pg
        ml --> pg
        pg --> neo
        pg --> api
        pg --> chat
        neo -- "read-only MCP" --> chat
    end
    src --> bronze
    web --> api
    web --> chat
```

Why each piece is there, and what it costs, is in the
[case study](https://nyccrime.fyi/case-study#stack). Neo4j holds which areas border which
(computed from the city's boundary files), so "within two borders of the 75th precinct" is one
pattern, `-[:ADJACENT_TO*1..2]-`; the [query and its result](https://nyccrime.fyi/case-study#graph)
are on the case study.

## The chat assistant

**The problem.** A chatbot that writes its own SQL and then its own prose can be wrong in two
ways that look the same: the query is quietly wrong, or the number in the answer was never in
the result. Crime figures that are wrong but sound confident are worse than no answer.

**Deterministic analytics, not text-to-SQL.** The model only *reads* the question: it fills in
a structured plan (dataset, metric, areas, period, crime types, grouping, top-N). Code checks
that plan and resolves its parts:

- relative dates ("last month", "year to date") in New York time against the latest data date;
- crime types against the NYPD catalog, with misspellings;
- borough aliases;
- places through a gazetteer, with ambiguous matches turned into a question back to the user.

A compiler then turns the plan into one parameterised, read-only SELECT. No user text and no
model-chosen identifier is spliced into SQL, and no model writes a query. Every limit in the
question (place, dates, crime type, age, subway and so on) must be used by the compiled query;
if one can't be applied, the chat says which and gives no figure. Words the chat doesn't know are
declined by name only where they would narrow what is counted ("robberies of taxi drivers"), so
ordinary talk around a question is left alone. A declined limit stays open in the conversation
until it is dropped or replaced, and a street or address is refused with the surrounding
neighborhood offered as a separate, wider alternative. Compiled SQL also passes a
sqlglot guard and runs as a read-only role with a 15-second timeout. For questions about
bordering areas, one fixed query reads the borders from Neo4j through a read-only MCP server,
and the counts still come from compiled SQL.

**Explicit forecasts, planned and written by code.** A forecast question that names one
supported crime type, one numbered area (precinct, council district or neighborhood code) and
exact dates needs no model: code reads the request, looks up the stored forecasts and writes
the answer. Totals and daily means are computed in code from the unrounded point forecasts,
then recomputed by a second check before they are shown. The daily range bounds are never added
up. Model name, version, issue time, training-data cutoff and horizon are quoted only from the
[forecast ledger](docs/FORECAST_LEDGER.md), an insert-only record of issued forecasts. The
answer says so when no ledger row matches, or when the ledger can't be read.

**Failed turns leave nothing behind.** A turn that fails or is cancelled commits no
conversation state: tests compare every stored PostgreSQL row before and after. The next
follow-up works from the last completed turn.

**Evidence-validated answers.** The writer sees an evidence packet (the query, its parameters,
the rows, an exact summary, caveats) and must return, after its prose, typed claims that point
at a specific query, row and column. Code checks every claim against that cell: value, unit,
area, period and crime type, plus rate parts, ranking order and ties, comparison direction and
forecast bounds. Every number in the prose must belong to a checked claim. An answer that fails
is regenerated once with the problems listed. If it fails again, the user gets a data-only
answer assembled by code. "Safe/dangerous" labels, causal claims, probabilities of
victimisation and individual risk are rejected in code. Details:
[rag/DESIGN.md](rag/DESIGN.md).

**Data:** NYPD complaints and arrests since 2006, shootings since 2006, subway ridership and
2020 Census population, updated when the NYPD publishes, quarterly. "Recent" therefore means
up to the latest release, which can be months old; every answer states the period it covers.

**What you can ask** (English or Spanish):

| Category | Example |
|---|---|
| Counts and trends | "How many robberies were there in Brooklyn in 2024?" · "Complaints by month in the 75th precinct in 2024" |
| Rates and rankings | "What are the top 5 neighborhoods by crime rate in 2025?" · "Which neighborhood has the lowest crime rate?" |
| Comparisons | "Compare Brooklyn and Queens in 2025" |
| Shares | "What share of complaints in the Bronx were robberies in 2025?" |
| Arrests, shootings, subway | "What was the arrest rate per 100 complaints in Manhattan in 2025?" · "How many shooting incidents were there in the Bronx in 2022?" · "Which subway stations have the most crime per million riders?" |
| Forecasts | "Forecast robbery complaints for the 75th Precinct from December 24 through December 30, 2026" · "Forecast crime in Brooklyn for next week" |
| Neighbors (graph) | "Which precincts border the 75th precinct?" |
| Follow-ups | "What about 2023?" · "And robberies?" · "Same for Harlem" |

Questions with no data-backed answer get an explanation, not a guess: "Why did crime rise?", or
anything about a named person or an exact address. Questions about personal safety or the safest
time to go somewhere are answered by code with a fixed explanation, before any model or query
runs.

**Limitations.**

- The model runs on Groq's free tier: roughly 40–60 questions a day for the whole site. Past
  that, the chat says when it will work again.
- Outside the explicit forecasts above, the planner is a language model, and a compound request
  can be misread. Named areas ("Bushwick") and relative dates ("next week") may go through it.
  Checks catch unsupported numbers, not every misreading, so check how the question was read.
- In chat, total-complaint, borough and citywide forecasts are point estimates with no range.
- There is no statistically valid weekly range: daily ranges cannot be added to make one.
- There is no hourly forecast. Hour-of-day figures describe past complaints only.
- NYPD publishes complaint data quarterly, so forecasts start from data that can be months old.
- Nothing here estimates personal risk or a safe time or place.
- Validation can reject a correct answer; the user then gets the plainer data-only answer.
- The data is reported complaints, not all crime. Reporting and enforcement vary by
  neighborhood. Rates use 2020 population and are not personal risk.
- One process serves the chat, with 4 questions answered at once and 8 queued. Past that,
  requests get a 503 with `Retry-After`.

**Privacy and security.**

- Questions about individuals are refused by code before any model or query runs: the refusal
  needs no model quota and works when the models are rate limited.
- Compiled SQL never selects coordinates, and results are stripped of them.
- Questions are logged for quality review (Langfuse) and visitors are told so; the answer
  cache stores no question text.
- The data path is read-only end to end: Postgres role `ai_agent` with
  `default_transaction_read_only` and a statement timeout, and Neo4j through a read-only MCP
  server. `rag/scripts/verify_readonly.py` checks the role.
- Per-visitor rate limits in nginx (429 with `Retry-After: 60`); a strict script CSP.
- The API image runs as a non-root user and contains no ML packages.

## Model evaluation

Four different things, not to be confused:

| | What it is | Status |
|---|---|---|
| Historical held-out evaluation | The model against baselines on the last eight weeks of published data, held out of training | Recomputed with each nightly training run; the results below |
| Forecast generation | Training, then writing and recording the coming days' forecasts | Scheduled nightly |
| Production outcome evaluation | Forecasts as issued, scored once NYPD publishes the real counts | Built, but its DAG was **paused** when last verified, on December 19, 2026; no production accuracy is claimed |
| Backtesting | Replaying many past forecast dates | Manual only, never scheduled; its DAG was paused when last verified, on December 19, 2026 |

The held-out evaluation compares the model with two baselines on the same data: forecasts made
each week over those eight weeks, for every later day, none of it seen in training. WAPE is
total absolute error as a share of actual complaints (lower is better); coverage is how often
the actual count fell inside the 80% range. The farthest day scored is 49 days ahead, while the
site shows days further out. It covers the direct crime-type model, including its own area totals.
The daily totals on the overview and forecast pages come from a separate recursive model (each
forecast day feeds the next).

A one-time backtest on December 23, 2026 covered both models at longer distances, from 16
quarter-end cutoffs. At 85–91 days past the cutoff, the citywide 80% range held only 68% of days
(95% interval 57–79%), and it fell short at shorter distances too, so the site no longer shows it.
Ranges for area totals held 76–81%, and crime-type ranges 84–86% (92% for neighborhoods, wider
than intended). Method and results: [case study](https://nyccrime.fyi/case-study#horizon-evaluation).
Original specification, code, frozen results and a check that recalculates these figures:
[research/forecast-horizon-2026-12-23](research/forecast-horizon-2026-12-23/README.md).

| Every crime type | Seasonal naïve | Poisson regression | **LightGBM (live)** | LightGBM 80% coverage |
|---|---|---|---|---|
| Precincts | 47.3% | 48.4% | **44.7%** | 86% |
| Council districts | 39.5% | 39.6% | **37.4%** | 84% |
| Neighborhoods | 68.5% | 79.7% | **64.9%** | 92% |

LightGBM has the lowest error in every area type, series and horizon (1–7, 8–28, 29–49 days),
but by modest margins over the seasonal naïve baseline: 4–6% across crime types, 1–7% on
daily totals (about 1% for council districts). For daily totals its range covers 77–83%,
close to the 80% target. Run of data through Sep 30, 2026; the
[live table](https://nyccrime.fyi/case-study#evaluation) shows the latest training run
(`airflow/nyc_crime_scripts/gold_ml/evaluation.py`, `GET /api/model-evaluation`).

**Why not just a seasonal baseline?** A feature ablation retrained the model at four forecast
dates over the past year (12 runs across the three area levels). The baseline lost all 12;
its error was on average 8% higher per crime type and 10% higher on daily totals, most in
December, when holidays break the same-weekday pattern. Given only the baseline's own inputs,
LightGBM does no better than the baseline: the lift comes from combining recent and long-run
levels with last year's counts. Full table on the
[case study](https://nyccrime.fyi/case-study#lift)
(`airflow/nyc_crime_scripts/gold_ml/ablation.py`).

![Model evaluation on the case study page](docs/screenshots/evaluation.png)

## Responsible use

The forecasts are of **reported complaint counts** per area and day, not predictions about
people, personal risk or safety. Reporting rates and police activity differ between neighborhoods, so the data carries
those biases, and it is **not for policing or enforcement decisions**. Demographics are as the
NYPD recorded them. The assistant can be wrong and won't give details about individual victims
or exact locations. More on the [case study page](https://nyccrime.fyi/case-study#responsible-use).

## Run it locally

Docker Desktop with 12 GB of memory and about 25 GB of disk, plus a free
[Groq API key](https://console.groq.com/keys).

```bash
cd infra
cp .env.example .env          # fill in every CHANGE_ME
docker compose up -d --build  # site: http://localhost:8080, Airflow: http://localhost:8088
```

In Airflow, unpause the `nyc_crime_*` DAGs and trigger `nyc_crime_bronze_etl`. The first run
downloads about 16 million NYPD rows (one to two hours), then builds forecasts and the chat's
graph. Details: [docs/REFERENCE.md](docs/REFERENCE.md#running-it).

## Tests and evaluation

```bash
cd airflow  && uv run ruff check . && uv run pytest -q
cd backend  && uv run ruff check . && uv run black --check . && uv run pytest -q
cd rag      && uv run ruff check src tests loadtest && uv run pytest -q
cd rag      && uv run python -m nyc_crime_rag.evals.offline        # 243 deterministic cases
cd frontend && npm run lint && npm test && npm run build
cd airflow  && uv run python ../research/forecast-horizon-2026-12-23/tools/verify.py   # published backtest figures
```

GitHub Actions runs all of these on every pull request. It also validates the Compose files,
builds and smoke-tests both backend images, audits dependencies and runs a short load
invariant check. The last run on `main` before this was written, on 2026-12-19:

| Environment (GitHub Actions) | Tests |
|---|---|
| Chat service, with a scratch PostgreSQL | 1,292 passed |
| Chat service, offline evaluation | 243/243 |
| Pipeline (Airflow, Spark), with a scratch PostgreSQL | 147 passed |
| Backend API | 74 passed |
| Frontend | 50 passed, 1 skipped |

Without PostgreSQL, the chat tests that need it are skipped. The chat has three separate suites ([rag/EVALS.md](rag/EVALS.md)):

| Suite | What it shows | Latest result |
|---|---|---|
| Offline (243 cases, no model) | The code around the model routes, resolves, clarifies, compiles safe SQL and rejects unsupported claims as specified | 243/243 (2026-12-23). Written alongside the code, so this is a regression guarantee, not real-world accuracy |
| Live (72 questions, real model and data) | End-to-end answer accuracy, latency, model calls | **Not run on the current version**; no live accuracy is claimed |
| Load and failure (real API, fake model) | Overload, isolation, disconnects, failures, shutdown | Local, 2026-12-17: 40 simultaneous questions gave 12 answered and 28 refused with 503 + `Retry-After`; 0 cross-conversation leaks in 40 turns; 0 lost turns; cached answers start in 4.4 ms p95; 6 in-flight answers finished after SIGTERM, with exit at 14.2 s. These are harness numbers, not production latency ([rag/loadtest/README.md](rag/loadtest/README.md)) |

## Deployment

The website is a Cloudflare Worker that GitHub Actions deploys on every merge to `main` that
touches `frontend/`. It serves the built site as static files and forwards only `/api` and
`/rag-api`, with a shared secret, through a Cloudflare Tunnel to nginx on the Docker host, which
opens no ports: [deploy/cloudflare.md](deploy/cloudflare.md). The API, data and chat are
deployed to that host separately. When a deploy replaces files an open tab still needs, the
Worker answers 404 (never the app's HTML), and the page reloads once or offers a Reload button.

Running everything on one free cloud server instead: [deploy/README.md](deploy/README.md).
Rolling out a change to the host, checking it and rolling it back:
[deploy/RUNBOOK.md](deploy/RUNBOOK.md).

## More

- [docs/REFERENCE.md](docs/REFERENCE.md): every page, how NYPD data differs from Chicago's,
  loading the data, development without Docker, the API and the data sources
- [docs/AIRFLOW_CREDENTIALS.md](docs/AIRFLOW_CREDENTIALS.md): how the pipeline keeps passwords out
  of what Airflow stores, and how to change them.
- [rag/DESIGN.md](rag/DESIGN.md): how the chat assistant works
