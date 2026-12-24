# Product experience v2: from portfolio dashboard to public data product

**NYC Crime Intelligence:** explore reported crime, understand what is changing, examine
forecasts, and verify every answer.

This document records the audit done before the first product-experience PR, the decisions
that PR makes, and what is left for later PRs. The site's subject is aggregate *reported*
crime. It is not a danger map and not predictive policing. Personal-safety language is out of
scope (see *Language*).

## 1. Audit (main at efefa91, before any change)

### How it was checked

- Lint, unit tests and the production build were run on `frontend/`.
- The built `dist/` was served locally the way Cloudflare Workers Static Assets serves it
  (`wrangler.jsonc`: an exact file, then the SPA's `index.html` with status 200).
- Chromium (Playwright) loaded every public route at 1440×900, 768×1024 and 390×844, in light
  and dark mode. The API answered with **synthetic fixtures** shaped like `src/api.ts`.
- External requests, including map tiles, were blocked. Production was not contacted.

### Baseline

| Check | Result |
|---|---|
| `npm run lint` | clean |
| `npm test` | 23 / 23 pass |
| `npm run build` | passes |
| Initial JS (`index-*.js`) | 337.1 kB (111.5 kB gzip) |
| Initial CSS | 70.9 kB (19.0 kB gzip) |
| Largest lazy chunk | Vega embed, 771 kB (268 kB gzip), chat only |
| Routes | `/` (forecast), `/area`, `/analytics`, `/shootings`, `/subway`, `/chat`, `/architecture`, `/case-study`. There is no catch-all route: an unknown path renders the header and an empty page. |

### Confirmed problems

1. **One title for every route.** `index.html` has `<title>NYC Crime Forecast</title>` and
   nothing changes it. The initial HTML of every route has no description, canonical URL,
   Open Graph data or visible text: `<div id="root">` is empty until the JavaScript runs.
2. **`/robots.txt` and `/sitemap.xml` return the SPA.** Neither file exists, and
   `not_found_handling: "single-page-application"` answers both with `index.html` and status
   200 (`text/html`). nginx's `try_files … /index.html` does the same.
3. **Lazy routes show only "Loading…".** With route chunks delayed by 2.5 s, every route but
   `/` showed the header, a bare `Loading…`, the footer, and no heading. This applies to
   `/area`, `/analytics`, `/shootings`, `/subway`, `/chat`, `/architecture` and
   `/case-study`. On `/chat` there is no footer either.
4. **Content starts at opacity 0.**
   - `App.tsx` wraps every route in a Framer Motion `motion.div` that starts at `opacity: 0`.
     After a click, the route was at opacity 0.35 and its H1 at 0 at 150 ms. Both were fully
     visible only at 600–1000 ms.
   - `useReveal` hides every card (`.reveal { opacity: 0 }`) until it scrolls into view. On
     `/analytics`, three cards were still invisible after load.
   - The page headers use a CSS `rise` animation from opacity 0.
   - Because the route fade is driven by JavaScript animation frames, it stalls wherever
     frames are throttled. This was not reproduced headless: the background tab reported
     itself as visible, so "invisible for several seconds" is **plausible but unconfirmed**.
   - With reduced motion, nothing was left invisible.
5. **The homepage is one large forecast dashboard.** In this order it holds:
   - area-level controls;
   - a map of *predicted crimes* with a crime-type table;
   - seven forecast-day cards;
   - the full weekly CompStat table;
   - a trend chart;
   - the anomaly (alerts) card.

   The H1 is "The week ahead, citywide." Nothing introduces what the site is.
6. **Architecture is in the primary navigation.** The seven tabs are Forecast, Your area,
   Analytics, Shootings, Subway, Chat and Architecture. On phones the tabs are Forecast, Area,
   Analytics, Chat and More.
7. **The case study presents the site as a rebuild.** "What I built" says it "follows that
   project's architecture, pages and chat assistant design, rebuilt on NYPD data".
8. **Copy that turns complaints into crimes or harm:**
   - "Predicted crimes" in the map (`CrimeMap.tsx`) and on the forecast cards
     (`ForecastStrip.tsx`);
   - "Crime around your block." (`AreaPage`);
   - "Ask the data anything." (`ChatPage`);
   - "Hardest-hit neighborhoods" (`ShootingsPage`);
   - "Who is affected" (`DemographicsCard`).
9. **Selector semantics.** `Segmented` controls are toggle-button groups (`aria-pressed`)
   with no arrow-key movement, not radio groups.
10. **The address privacy wording needs care.** Addresses typed on `/area` travel in the query
    string of `/api/place/search` and `/api/place/profile`, and the nginx access log (on by
    default) records request URLs. The backend also logs GeoSearch failures, and the
    exception text can include the request. The site therefore **cannot truthfully say that
    addresses "are not retained"**. The new copy says what is true: they are not stored in the
    site's database. Dropping query strings from those logs is a separate, backend and infra
    change.

Not a problem: no "safety score" is shown (the API's deprecated `safety_score` is ignored).
The responsible-use limitations on `/case-study` and in the footer are clear and stay.

## 2. PR 1: product shell, overview and SEO

### Information architecture

| Desktop | Mobile tab | Route |
|---|---|---|
| Overview | Overview | `/` (new overview) |
| Explore | Explore | `/analytics` (dedicated explorer later) |
| Forecasts | Forecast | `/forecasts` (the former homepage) |
| Places | (More) | `/area` (permanent place pages later) |
| Ask | Ask | `/chat` |
| More ▾ | More | Subway, Shootings, Trends, Methods & accuracy, Architecture, About / case study |

- *Trends* points to the trend chart on `/forecasts` (`/forecasts#trend`) until a trends page
  exists.
- *Methods & accuracy* points to `/case-study#evaluation`.
- `/forecast` redirects permanently to `/forecasts`, in `_redirects` for Cloudflare and in
  nginx for the self-hosted origin, plus a client-side redirect.
- Every existing route keeps working.

### Overview (`/`) sections

1. **Hero and freshness strip.** The dates come from the API: the complaint data, CompStat
   and forecast "through" dates, plus the assistant's status. None is hard-coded.
2. **This week in NYC.** CompStat cards: total major felonies, change from the same week last
   year, largest category increase and largest category decrease. Preliminary CompStat is
   never combined with quarterly complaint totals.

   Changes between counts follow one rule everywhere (`frontend/src/countChange.ts`: the cards, the
   weekly table and the Area page):

   | Earlier count | Shown |
   |---|---|
   | Missing | "no comparison"; a missing value is never read as zero |
   | 0–19 | Both counts and the difference ("1 → 5", "+4"), with no percentage |
   | 20–49 | The same, then the percentage, labelled as having a small base |
   | 50 or more | The percentage |

   The thresholds are a presentation policy, not a test of statistical significance. The API and
   its percentages are unchanged.
3. **Explore the city.** One choropleth of neighborhoods, defaulting to complaints per
   100,000 residents, with a period selector (latest 12 months, or one forecast day), a
   crime-type selector, a count/rate toggle and a selected-area inspector. The API has no
   per-type historical map, so choosing a crime type switches the map to a forecast day (the
   page says so). Other area levels stay on `/forecasts` ("Open full explorer").
4. **The next seven days.** Observed values as a solid line, the forecast dashed, and
   a divider labelled "Last observed data". No range is drawn: the citywide one missed its 80%
   target in testing, so the values are labelled experimental point forecasts. It shows the
   data cutoff, forecast window and horizon, with a table alternative. The API does not expose a forecast
   issue date yet (the forecast ledger is not served), so none is shown rather than one
   being guessed.
5. **Find your place.** Address search, through the existing `/area` lookup (NYC GeoSearch).
   Neighborhood, precinct and station names are not searchable yet: that needs the place
   pages PR.
6. **Ask NYC crime data.** Suggested questions link into the assistant. Nothing is sent
   until the visitor presses Send.
7. **Trust strip.** It links to methods and limitations.

### Visual system

- Tokens live in `src/index.css`.
- Surfaces: warm white or graphite opaque cards, a 1 px border, minimal shadow and a 22 px
  radius. Glass is used only for navigation and floating controls.
- Brick red is the only accent.
- Layout: 1280 px maximum width; sections spaced 64–96 px on desktop and 40–64 px on mobile.
- Type: the system font stack, with a smaller H1 on internal pages.
- The skyline is behind every page: afternoon to sunset in light mode, dusk to a starry midnight in
  dark mode, changing with scroll.
- Motion runs 180–350 ms. It is transform-only, so content is never at opacity 0 waiting for
  JavaScript, and it is honoured by `prefers-reduced-motion`.

### Loading and errors

- Each lazy route has a fallback that already shows that route's own heading and
  introduction, with layout-sized skeleton blocks.
- A failed chunk shows a retry state.
- A failed API request shows a scoped message inside its own card; the page stays.
- Unknown paths render a "Page not found" page marked `noindex`.

### Search discovery

- `public/robots.txt` and a generated `sitemap.xml` are real files.
- The build writes one HTML file per route (`dist/forecasts.html`, …). Each has:
  - a unique title and description;
  - a canonical URL, with query and filter variants canonicalising to the base route;
  - Open Graph and Twitter tags;
  - JSON-LD: `WebSite`, `WebPage`, `BreadcrumbList`, and `Dataset` where relevant;
  - the route's heading and introduction as static HTML. React replaces that HTML when it
    renders.
- JSON-LD is a non-executable data block, so the `script-src 'self'` CSP is unchanged, and a
  test checks that no other inline script exists.
- The site makes no claim of affiliation with the NYPD or the City of New York.

### Language

**Use:**
- reported complaints; recorded shooting incidents;
- complaints per 100,000 residents; forecast complaint volume; likely range;
- data through; compared with the same period last year;
- insufficient evidence; not available.

**Never use in product copy:**
- safe or safest; dangerous or most dangerous;
- "crime will happen"; "chance of being a victim"; "police should patrol here";
- criminal hotspot; "predict who will commit a crime";
- hardest-hit; "AI knows";
- "real-time" (the data is not real-time).

Responsible-use statements may still *deny* these, for example "nothing here predicts who
will commit a crime". A test enforces this.

## 3. Later PRs (not started)

- **Explore:** a dedicated explorer with geography, metric and period, slope charts and
  ranked dot plots.
- **Places:** permanent, indexable place pages (`/places/<borough>/<neighborhood>`).
- **Forecast accuracy:** actual-versus-forecast results from the forecast ledger, once the
  evaluation DAG is approved and has finalized outcomes.
- **Address logging:** strip query strings from the place-lookup access and error logs, so
  addresses can truthfully be said not to be retained.
