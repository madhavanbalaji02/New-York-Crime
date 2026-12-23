# Reference

Details behind the [README](../README.md): every page, how NYPD data differs from Chicago's,
setting up and loading the stack, tests, the API and the data sources.

## What it does

- **Forecast** (`/`): predicted daily crime counts per neighborhood, precinct or council
  district, in total and by crime type, with a daily range for single areas (citywide totals are
  experimental point forecasts without one), on a map (counts or crimes
  per 100,000 residents) and in trend charts. An *Unusual increases* card lists precinct and
  crime pairs far above their usual level for the season (Poisson test against the same 90
  days in the three years before). A *Latest NYPD weekly numbers* card shows the newest
  CompStat week for the city or the selected precinct, which runs months past the complaint
  records.
- **Your area** (`/area`): type an address and see its neighborhood and precinct, crime per
  resident against the city, monthly history, the coming week's forecast, nearby shootings
  and the nearest subway station.
- **Analytics** (`/analytics`): weekday × hour heatmap, peak times, complaints compared with
  arrests by crime type, and who victims and suspects are (age, sex, race, as reported), 2006
  to today.
- **Shootings** (`/shootings`) and **Subway** (`/subway`): shooting incidents since 2006, and
  crime per million riders at every subway station.
- **Chat** (`/chat`): ask "How many robberies were there in Bed-Stuy in 2024?" and get an
  answer, the data behind it, the query, a chart, and a map when the answer ranks areas.
  Buildings and addresses work too: NYC's GeoSearch places them in their neighborhood. A
  question about a safe time, personal risk or the chance of becoming a victim ("safe time to
  visit One World Trade Center tomorrow", "¿cuál es la hora más segura para visitar …?") gets
  a fixed, code-written limitation in English or Spanish before any model, query or address
  lookup (reported complaints are not probabilities, and there is no hour-level forecast),
  then three choices: the historical pattern, the area's daily forecast, or official emergency
  contacts and alert services (fixed links to Notify NYC, NYC Emergency Management, NYPD and
  311; the site has no live information). "Tomorrow" that disagrees with a written date is
  asked about first. Whatever route an answer took, one that recommends a time or states
  someone's risk is replaced by the fixed limitation. The historical hourly pattern ("hourly
  pattern of reported complaints near One World Trade Center on Sundays") is the average of
  reported complaints per comparable day for the whole neighborhood (not the building or a
  radius around it), with its dates, weekday, number of days, numerator and denominator
  (`rag/src/nyc_crime_rag/safety.py`).
  - *Midnight:* the pipeline stores 00:00 when NYPD's time is missing or invalid
    (`airflow/nyc_crime_scripts/silver/build_silver.py`) and drops seconds, so a time of
    exactly 00:00 mixes real midnight reports with unknown times. Those complaints are shown
    separately, with their count and share and that note, and are not put in any hour; the
    00:00–00:59 row counts 00:01 to 00:59. A source-level audit (exact-00:00 share by year,
    crime type and area against the neighbouring minutes) has not yet been run against
    production data.
- **Architecture** (`/architecture`): how the pieces fit together, for non-engineers, and
  the latest data-quality check results.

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
  localhost. [deploy/README.md](../deploy/README.md) puts it online for free (Oracle Cloud
  Always Free, DuckDNS, Caddy HTTPS); [deploy/cloudflare.md](../deploy/cloudflare.md) is how the
  live site, https://nyccrime.fyi, runs: the website on Cloudflare Workers, deployed by
  GitHub Actions, with the data reached through a Cloudflare Tunnel.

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

In Airflow, unpause the five `nyc_crime_*` DAGs and trigger **`nyc_crime_bronze_etl`**. The
first run downloads ~10M complaints and ~6M arrests (allow one to two hours, more without a
Socrata token), builds silver and gold with Spark, loads Postgres, then triggers:

1. `nyc_crime_predict_daily` (with retrain): trains the total-forecast models and writes
   predictions for every area,
2. `nyc_crime_gold_ml`: per-crime-type forecasts for each area type,
3. `nyc_crime_neo4j_sync`: the chat assistant's graph (last five years) and knowledge corpus.

After that the website is fully populated. The ETL DAG runs every morning and only does work
when NYPD has published something new; `predict_daily` runs nightly so the forecast always
reaches a week past today. `nyc_crime_compstat_weekly` checks every morning for NYPD's new
weekly CompStat PDFs and loads them into `compstat_weekly`.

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
cd airflow  && uv run ruff check . && uv run pytest -q    # Spark tests need NYC_TEST_SPARK_JARS,
            # the forecast ledger tests LEDGER_TEST_PG_DSN (a scratch PostgreSQL)
cd backend  && uv run ruff check . && uv run black --check . && uv run pytest -q
cd rag      && uv run ruff check src tests loadtest && uv run pytest -q
cd rag      && uv run python -m nyc_crime_rag.evals.offline    # 243 deterministic cases, no model
cd frontend && npm run lint && npm test && npm run build
```

CI runs all of these plus `docker compose config`, both backend images' smoke tests,
dependency audits and a load invariant check (`.github/workflows/ci.yml`). The three chat
suites (offline, live, load) are described in [rag/EVALS.md](../rag/EVALS.md).

The chat assistant also has a live accuracy suite of 72 questions. For data questions the right
answer is computed from the database at run time and scored on the numbers and names in the
answer; guardrail, privacy and clarification cases are scored on the behaviour
(`rag/src/nyc_crime_rag/evals/`). It asks the live chat service, so it spends Groq quota and
is paced for the free tier:

```bash
docker exec nyc_crime_rag python -m nyc_crime_rag.evals.run --pause 15
```

## Backend API

| Endpoint | Returns |
|---|---|
| `GET /health` | Service health (on the backend's own port, 8000; not under `/api`, so not reachable through the website) |
| `GET /api/stats/summary` | Record counts and date range |
| `GET /api/map/{granularity}` | GeoJSON areas with crime counts or forecasts (`neighborhood`, `precinct`, `council_district`) |
| `GET /api/trend/{granularity}` | Actual vs. predicted daily counts, citywide or one area |
| `GET /api/analytics` | Heatmap, peak times, complaints vs arrests |
| `GET /api/analytics/demographics` | Victim and suspect age, sex and race shares |
| `GET /api/studio/{area_type}` | Per-crime-type forecasts per area |
| `GET /api/alerts` | Unusual increases in the latest 90 days, per precinct and crime type |
| `GET /api/shootings` | Shooting incidents, victims and murders by year, borough and area |
| `GET /api/subway` | Subway crime per station and per million riders |
| `GET /api/place/search`, `/api/place/profile` | Address lookup and the profile of the area around a point |
| `GET /api/quality` | The latest data-quality check results |
| `GET /api/model-evaluation` | The forecast against two baselines on held-out days: MAE, WAPE, 80% interval coverage |
| `GET /api/compstat` | The newest NYPD CompStat week, citywide or for `?precinct=` |

The chat service exposes `POST /rag-api/chat` (server-sent events), `POST /rag-api/feedback`
and `GET /rag-api/health`.

## Data sources

All from [NYC Open Data](https://opendata.cityofnewyork.us/):

- NYPD Complaint Data Historic (`qgea-i56i`) and Current Year To Date (`5uac-w243`)
- NYPD Arrests Data Historic (`8h9b-rp9u`) and Year To Date (`uip8-fykc`)
- NYPD Shooting Incident Data Historic (`833y-fsy8`) and Year To Date (`5ucz-vwe8`)
- Police Precincts (`y76i-bdw7`), City Council Districts (`872g-cjhh`), 2020 Neighborhood
  Tabulation Areas (`9nt8-h7nd`)

Plus:

- MTA Subway Hourly Ridership, monthly totals (`ak4z-sape`, data.ny.gov)
- 2020 Census block populations (US Census Bureau TIGERweb), for rates per 100,000 residents
- NYC GeoSearch (Planning Labs) for the address lookup
- NYPD CompStat weekly reports (PDFs on nyc.gov, citywide, patrol borough and precinct),
  read with pypdf; each report is rejected unless its seven major crimes sum to its total

Forecasts are kept, with the model that issued them, and scored against the actual counts
once NYPD publishes them: see [FORECAST_LEDGER.md](FORECAST_LEDGER.md).

Counts are reported complaints, not all crime. Rates divide by residents, not visitors, so
commercial areas such as Midtown still rank high; areas with almost no residents (parks,
airports, Rikers Island) get no rate.
