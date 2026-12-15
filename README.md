# NYC Crime

Forecasts, dashboards and a chat assistant for New York City's reported crime, built end to
end on NYPD open data: an Airflow + Spark + Iceberg pipeline, LightGBM forecasts with likely
ranges, a FastAPI backend, a LangGraph assistant, and a React site served from Cloudflare.

**Live: [nyccrime.fyi](https://nyccrime.fyi)** ·
[Technical case study](https://nyccrime.fyi/case-study) ·
[Model evaluation](https://nyccrime.fyi/case-study#evaluation) ·
[Responsible use](https://nyccrime.fyi/case-study#responsible-use)

Built by **Madhavan Balaji** ([portfolio](https://madhavanbalaji.com) ·
[LinkedIn](https://www.linkedin.com/in/madhavanbalaji/)).

> **Credit.** This project is inspired by Vigneshwarr's **Chicago Crime Project**
> ([live site](https://chicagocrimeproject.vigneshwarr.com/) ·
> [source code](https://github.com/Vigneshwarr3/chicago_crime_project)). Seeing his work is
> what made me want to build the same idea for New York City. I followed its architecture,
> pages and chat assistant design, rebuilt them on NYPD open data, and added the Airflow,
> Spark and Iceberg pipeline, the data-quality gate, per-crime-type forecasts with likely
> ranges, the baseline evaluation and the Cloudflare deployment. Thank you, Vigneshwarr.

![Forecast page](docs/screenshots/forecast.png)

## What it does

- **Forecast**: expected daily complaints for the week ahead per neighborhood, precinct and
  council district, in total and for 12 crime types, with an 80% likely range.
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

```
NYC Open Data (NYPD complaints, arrests, shootings; boundaries; MTA; Census)
        │  Airflow: daily check for a new quarterly release
        ▼
MinIO ──► bronze ──► silver + gold (Spark on Iceberg) ──► data-quality gate ──► PostgreSQL
                                                                     │            │
                         LightGBM forecasts, versioned in MLflow ◄───┘            ▼
                                                                             Neo4j graph
                                                                                  │
                FastAPI (/api)                 chat: LangGraph + Groq (/rag-api)
                      └──────────────┬───────────────┘   Neo4j via read-only MCP
                                     ▼
              React site on Cloudflare Workers ── Cloudflare Tunnel ── Docker host
```

Why each piece is there, and what it costs, is in the
[case study](https://nyccrime.fyi/case-study#stack).

## Model evaluation

The live model is scored nightly against two baselines on the same held-out data: forecasts
made each week over the last eight weeks of data, for every later day, none of it seen in
training. WAPE is total absolute error as a share of actual complaints (lower is better);
coverage is how often the actual count fell inside the 80% range.

| Every crime type | Seasonal naïve | Poisson regression | **LightGBM (live)** | LightGBM 80% coverage |
|---|---|---|---|---|
| Precincts | 47.3% | 48.4% | **44.7%** | 86% |
| Council districts | 39.5% | 39.6% | **37.4%** | 84% |
| Neighborhoods | 68.5% | 79.7% | **64.9%** | 92% |

LightGBM has the lowest error in every area type, series and horizon (1–7, 8–28, 29+ days),
but by modest margins over the seasonal naïve baseline: 4–6% across crime types, 1–7% on
daily totals (about 1% for council districts). For daily totals its range covers 77–83%,
close to the 80% target. Run of data through Sep 30, 2026; the
[live table](https://nyccrime.fyi/case-study#evaluation) updates nightly
(`airflow/nyc_crime_scripts/gold_ml/evaluation.py`, `GET /api/model-evaluation`).

![Model evaluation on the case study page](docs/screenshots/evaluation.png)

## Responsible use

The forecasts are counts of **reported complaints** per area and day, not predictions about
people. Reporting rates and police activity differ between neighborhoods, so the data carries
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

## Tests

```bash
cd airflow  && uv run ruff check . && uv run pytest -q
cd backend  && uv run ruff check . && uv run black --check . && uv run pytest -q
cd rag      && uv run ruff check src tests && uv run pytest -q
cd frontend && npm run lint && npm run build
```

GitHub Actions runs all four on every pull request, plus the Compose files' validation. The
chat also has an accuracy suite of about 45 questions scored against answers computed from the
database ([details](docs/REFERENCE.md#tests-and-linting)).

## Deployment

The website is a Cloudflare Worker that GitHub Actions deploys on every merge to `main`. API,
data and chat run in Docker and are reached through a Cloudflare Tunnel that opens no ports:
[deploy/cloudflare.md](deploy/cloudflare.md). Running everything on one free cloud server
instead: [deploy/README.md](deploy/README.md).

## More

- [docs/REFERENCE.md](docs/REFERENCE.md): every page, how NYPD data differs from Chicago's,
  loading the data, development without Docker, the API and the data sources
- [rag/DESIGN.md](rag/DESIGN.md): how the chat assistant works
