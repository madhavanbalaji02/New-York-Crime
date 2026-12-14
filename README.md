# NYC Crime Project

A dashboard for New York City crime data: where crime happens, how it changes over time, how
many crimes to expect in the coming days, and a chat assistant that answers questions about
the data in plain English.

This is a New York City version of
[Vigneshwarr3/chicago_crime_project](https://github.com/Vigneshwarr3/chicago_crime_project).
It keeps that project's architecture, pages and chat assistant design, rebuilt on NYPD open
data, and adds the data pipeline (Airflow, Spark, Iceberg) and a Docker Compose stack that
runs everything on one machine.

## What it does

- **Forecast** (`/`): predicted daily crime counts per neighborhood, precinct or council
  district, in total and by crime type, on a map and in trend charts.
- **Analytics** (`/analytics`): weekday × hour heatmap, peak times, and complaints compared
  with arrests by crime type, 2006 to today.
- **Chat** (`/chat`): ask "How many robberies were there in Bed-Stuy in 2024?" and get an
  answer, the data behind it, the query and a chart.
- **Architecture** (`/architecture`): how the pieces fit together, for non-engineers.

## How it works

```
NYC Open Data (Socrata): NYPD complaints + arrests, precinct / council district / NTA maps
        │  Airflow, daily check (NYPD publishes quarterly)
        ▼
MinIO ──► bronze (pyiceberg) ──► silver + gold (Spark on Iceberg) ──► PostgreSQL ──► Neo4j graph
                                                                          │
               LightGBM forecasts (MLflow): totals (backend/ml), per crime type (gold_ml)
                                                                          ▼
                         FastAPI backend (/api)        chat service (/rag-api)
                                         └──────────┬──────────┘
                                                    ▼
                                      React frontend (nginx)
```

| Folder | What's in it |
|---|---|
| [airflow/](airflow/) | DAGs and `nyc_crime_scripts`: Socrata ingest, boundaries + spatial join, Spark silver/gold, data-quality checks, Postgres load, Neo4j graph sync, per-crime-type forecasts |
| [backend/](backend/) | FastAPI API, daily total forecasts (`ml/`), Alembic migrations, MLflow server image |
| [rag/](rag/) | Chat assistant: FastAPI + LangGraph, Groq, Neo4j via a read-only MCP server, read-only SQL, knowledge corpus ([design](rag/DESIGN.md)) |
| [frontend/](frontend/) | React + TypeScript + Vite (Leaflet, Recharts, Vega-Lite), served by nginx |
| [infra/](infra/) | Docker Compose for the whole stack, Postgres image + init script, MCP server image |

## What is different from the Chicago version

NYPD data is shaped differently from Chicago's, and the design follows the data:

- **Two datasets each for complaints and arrests**: a historic file (2006 to last year) and
  a year-to-date file, merged in silver (the year-to-date copy wins on duplicates).
- **Published quarterly, not daily.** The newest data is one to four months old. The daily
  DAG checks the datasets' update stamps and stops early when nothing changed. Forecasts
  cover the gap between the latest data and today, so the forecast strip still means
  "the next 7 days".
- **No arrest flag on complaints.** Arrests come from their own dataset, so Analytics shows
  *arrests per 100 complaints* of the same crime type and years: a ratio of two counts, not
  a clearance rate (it exceeds 100 for drugs and weapons, which mostly come to light through
  arrests). The chat assistant sends arrest questions to SQL.
- **Areas.** Records carry only the precinct. Neighborhood (2020 NTA) and council district
  are added in Spark by a point-in-polygon join against the city's boundary files.
  Locations are withheld for rape and some other sex crimes, so those count only citywide.
- **Crime types.** NYPD offense codes (KY_CD) are mapped to about 45 clean types in 7
  categories (`airflow/nyc_crime_scripts/taxonomy.py`); 12 common ones get their own
  forecasts.
- **Hosting.** The Chicago project ran on an existing server (Vault, Cloudflare Tunnel,
  shared databases). Here `infra/docker-compose.yml` starts every service, bound to
  localhost.

## Running it

### What it needs

- **Docker Desktop** with at least **12 GB of memory** (Settings → Resources). The stack runs
  Postgres, MinIO, Neo4j, a Spark worker, Airflow and the services together.
- **Disk: about 25 GB free.** Images ~8 GB (Airflow + Spark + Java is the largest), the raw
  NYPD files and the Iceberg tables ~4 GB, Postgres ~6 GB with indexes, Neo4j ~2 GB, and
  headroom for Spark's temporary files.
- A free **Groq API key** for the chat assistant (https://console.groq.com/keys). Optional:
  a free Socrata app token to avoid download throttling, and Langfuse keys for tracing.

### Start the stack

```bash
cd infra
cp .env.example .env          # fill in every CHANGE_ME (letters and digits only)
docker compose up -d --build
```

| URL | What |
|---|---|
| http://localhost:8080 | The website |
| http://localhost:8088 | Airflow |
| http://localhost:8000/docs | Backend API docs |
| http://localhost:5000 | MLflow |
| http://localhost:9001 | MinIO console |
| http://localhost:7474 | Neo4j browser |
| http://localhost:8081 | Spark master |

### Load the data

In Airflow, unpause the four `nyc_crime_*` DAGs and trigger **`nyc_crime_bronze_etl`**. The
first run downloads ~10M complaints and ~6M arrests (allow one to two hours, more without a
Socrata token), builds silver and gold with Spark, loads Postgres, then triggers:

1. `nyc_crime_predict_daily` (with retrain): trains the total-forecast models and writes
   predictions for every area,
2. `nyc_crime_gold_ml`: per-crime-type forecasts for each area type,
3. `nyc_crime_neo4j_sync`: the chat assistant's graph (last five years) and knowledge corpus.

After that the website is fully populated. The ETL DAG runs every morning and only does work
when NYPD has published something new; `predict_daily` runs nightly so the forecast always
reaches a week past today.

### Develop without Docker

```bash
cd backend  && uv sync && uv run uvicorn nyc_crime_backend.main:app --reload --port 8000
cd rag      && uv sync && uv run uvicorn nyc_crime_rag.api:app --reload --port 9540
cd frontend && npm install && npm run dev     # http://localhost:5173
```

The services read the same variable names as `infra/.env` (see each folder's `.env.example`
or `config.py`), pointed at the databases the stack publishes on localhost.

## Tests and linting

```bash
cd airflow  && uv run ruff check . && uv run pytest -q    # Spark tests need NYC_TEST_SPARK_JARS
cd backend  && uv run ruff check . && uv run black --check . && uv run pytest -q
cd rag      && uv run ruff check src tests && uv run pytest -q
cd frontend && npm run lint && npm run build
```

CI runs all of these plus `docker compose config` (`.github/workflows/ci.yml`).

## Backend API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Service health |
| `GET /api/stats/summary` | Record counts and date range |
| `GET /api/map/{granularity}` | GeoJSON areas with crime counts or forecasts (`neighborhood`, `precinct`, `council_district`) |
| `GET /api/trend/{granularity}` | Actual vs. predicted daily counts, citywide or one area |
| `GET /api/analytics` | Heatmap, peak times, complaints vs arrests |
| `GET /api/studio/{area_type}` | Per-crime-type forecasts per area |

The chat service exposes `POST /rag-api/chat` (server-sent events), `POST /rag-api/feedback`
and `GET /rag-api/health`.

## Data sources

All from [NYC Open Data](https://opendata.cityofnewyork.us/):

- NYPD Complaint Data Historic (`qgea-i56i`) and Current Year To Date (`5uac-w243`)
- NYPD Arrests Data Historic (`8h9b-rp9u`) and Year To Date (`uip8-fykc`)
- Police Precincts (`y76i-bdw7`), City Council Districts (`872g-cjhh`), 2020 Neighborhood
  Tabulation Areas (`9nt8-h7nd`)

Counts are reported complaints, not all crime, and there is no population data, so the site
shows counts rather than per-capita rates.
