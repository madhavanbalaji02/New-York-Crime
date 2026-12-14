# NYC crime forecast — frontend

React + TypeScript + Vite, with Leaflet for the map, Recharts for the dashboard charts and
Vega-Lite for chat charts. Near-black background, white type, red brand, green for model
predictions (the look of the Chicago project this is modelled on).

Pages: **Forecast** (map of neighborhoods / precincts / council districts, 7-day forecast,
trend, per-crime-type forecast), **Analytics** (weekday × hour heatmap, complaints vs
arrests), **Chat** (the RAG assistant) and **Architecture**.

## Run it

Needs Node 22 and the backend on port 8000 (`docker compose up -d` in `../infra`, or
`uv run uvicorn nyc_crime_backend.main:app` in `../backend`).

```bash
npm install
npm run dev      # http://localhost:5173 — /api and /rag-api are proxied (vite.config.ts)
npm run lint
npm run build    # production bundle in dist/
```

## Where things live

| What | File |
|---|---|
| Header, nav, routes | `src/App.tsx` |
| Colors, spacing, all styling | `src/index.css` (design tokens at the top) |
| API endpoints, area types and response types | `src/api.ts` |
| Weather-style forecast cards | `src/components/ForecastStrip.tsx`, `src/forecast.ts` |
| Choropleth map | `src/components/CrimeMap.tsx`, `src/colorScale.ts` |
| Actual vs. predicted chart | `src/components/TrendChart.tsx` |
| Per-crime-type table (gold_ml) | `src/components/CrimeTypeTable.tsx` |
| Complaints vs arrests | `src/components/ArrestAnalyticsCard.tsx`, `KpiCard.tsx`, `ArrestByCrimeTypeChart.tsx` |
| Date and number formatting | `src/format.ts` |

The number of forecast days shown is not set here: the page shows every prediction dated
after today (New York time), and how far ahead those go comes from `forecast_days_ahead` in
`backend/src/nyc_crime_backend/core/config.py`. NYPD data is published quarterly, so the
trend chart shows a run of predicted days between the last real day and today.

## In Docker

`Dockerfile` builds the bundle and serves it from nginx; `nginx.conf` handles the SPA
fallback (so `/analytics` survives a hard reload) and proxies `/api` to the backend and
`/rag-api` to the chat service, so the browser only ever talks to one origin. The compose
file in `../infra` builds and runs it on http://localhost:8080.
