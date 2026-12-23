import { Segmented } from '../components/Segmented'
import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router'
import type {
  AreaEvaluation,
  EvaluationHorizon,
  EvaluationModel,
  EvaluationReport,
  EvaluationRow,
} from '../api'
import { endpoints } from '../api'
import { StatusMessage } from '../components/StatusMessage'
import { formatFullDate } from '../format'
import { PageHeader } from '../shell/PageHeader'
import { pageMeta } from '../seo/routes.mjs'
import { useApi } from '../useApi'
import { LINKS } from '../shell/links'

const META = pageMeta('/case-study')

// The engineering case study: who built it, the decisions behind it, how well the forecast
// does against simpler models (live from /api/model-evaluation), why each technology is in
// the stack, and what the forecasts must not be used for. Sections have ids so the footer can
// link to them (#evaluation, #stack, #responsible-use). The ablation (#lift) and the graph example
// (#graph) are fixed results from one-off runs, so their numbers are written here, not fetched.

const AREA_LABEL: Record<AreaEvaluation['area_type'], string> = {
  precinct: 'Precincts',
  council_district: 'Council districts',
  neighborhood: 'Neighborhoods',
}

const MODEL_LABEL: Record<EvaluationModel, { name: string; what: string }> = {
  seasonal_naive: {
    name: 'Seasonal naïve',
    what: 'Average of the same weekday over the last four weeks',
  },
  poisson_glm: {
    name: 'Poisson regression',
    what: 'Linear model on recent levels, weekday, month, holiday',
  },
  lightgbm: { name: 'LightGBM (live model)', what: 'Gradient-boosted trees, Poisson and quantile' },
}
const MODELS: EvaluationModel[] = ['seasonal_naive', 'poisson_glm', 'lightgbm']
const HORIZONS: { key: Exclude<EvaluationHorizon, 'all'>; label: string }[] = [
  { key: '1-7', label: '1–7 days' },
  { key: '8-28', label: '8–28 days' },
  { key: '29+', label: '29–49 days' },
]

const DECISIONS: [string, string][] = [
  [
    'Forecast crime types directly at every distance',
    'NYPD publishes quarterly, so the newest real day is one to four months behind today. Predicting tomorrow, then the day after from that, compounds errors over a hundred steps for 17 crime series in 390 areas. The crime-type forecasts instead use one direct model per area type, which predicts any day up to 150 days out with the distance as a feature. The daily totals on the overview and forecast pages, citywide included, come from a separate, recursive model that does go one day at a time, feeding each forecast into the next. Borough and citywide totals add up its area forecasts. Borough totals, in the chat, are point forecasts without a range; citywide totals are too, since their earlier range failed the test below.',
  ],
  [
    'Measure against baselines, and publish the result',
    'The live model is scored nightly on eight held-out weeks it never trained on, next to two simpler models. The table below is that run, including where the gain is small.',
  ],
  [
    'Stop the forecast when the data looks broken',
    'Ten data-quality checks run on every release. A failed check (rows lost, duplicates, dates in the future) ends that night’s run, so nothing is forecast from a bad load. Warnings are shown on the Architecture page.',
  ],
  [
    'Keep the chat read-only and show its work',
    'The assistant’s database logins can only read: Neo4j through a read-only MCP server, PostgreSQL as a SELECT-only role with a 15-second limit. Every query it writes is also checked before it runs, and each answer shows the data and the query behind it.',
  ],
  [
    'Design for a free AI quota',
    'The chat runs on Groq’s free tier. When the main model’s quota runs out it switches to a second model with its own quota, each visitor is rate limited, and the page says when the assistant is unavailable instead of failing silently.',
  ],
  [
    'Serve the site from the edge, keep the data private',
    'The website is a Cloudflare Worker deployed by GitHub Actions. Data requests travel through a Cloudflare Tunnel to the Docker stack, which opens no ports and refuses any request without the Worker’s secret.',
  ],
]

const WHY: { tool: string; why: string; tradeoff: string }[] = [
  {
    tool: 'Apache Airflow',
    why: 'Five scheduled pipelines with dependencies: ingest, then quality checks, then forecasts. Retries, run history and reruns of a single step come built in.',
    tradeoff: 'A cron job could start the scripts, but not order, retry or show them.',
  },
  {
    tool: 'Apache Spark',
    why: 'Cleans 16 million complaint and arrest rows and builds daily counts for every area, crime type and day, as distributed jobs that write Iceberg tables.',
    tradeoff:
      'One machine with pandas or DuckDB would manage this volume. Spark keeps the same jobs ready for a cluster, at the cost of JVM memory and start-up time.',
  },
  {
    tool: 'Apache Iceberg',
    why: 'Each quarterly release is an atomic snapshot that can be inspected or rolled back, and the forecasting job reads the gold tables from Python (pyiceberg) without starting Spark.',
    tradeoff: 'Plain Parquet files are simpler but have no atomic commits or table history.',
  },
  {
    tool: 'MinIO',
    why: 'S3-compatible storage for the raw downloads and the Iceberg warehouse, so the same code runs against Amazon S3.',
    tradeoff: 'A local folder would work on one machine only.',
  },
  {
    tool: 'PostgreSQL',
    why: 'Serves the website: indexed tables answer map, chart and forecast queries in milliseconds, and it stores the chat’s memory.',
    tradeoff: 'Iceberg is built for batch processing, not for quick lookups.',
  },
  {
    tool: 'Neo4j',
    why: 'Holds the last five years as a graph (crime, day, type, area, neighbouring areas) plus the chat’s knowledge notes with a vector index, so “nearby” and multi-step questions are one query.',
    tradeoff:
      'PostgreSQL answers single-area questions just as well. Which areas border which exists only in the graph, so questions that cross borders (below) are one pattern instead of spatial joins.',
  },
  {
    tool: 'MCP (Model Context Protocol)',
    why: 'The assistant reaches Neo4j only through a read-only MCP server: a standard tool interface the model cannot use to write.',
    tradeoff:
      'Calling the database directly from the agent would be simpler, with no hard read-only boundary.',
  },
  {
    tool: 'LightGBM',
    why: 'One model per area type covers 17 crime series in up to 262 areas, with Poisson and quantile objectives for the forecast and its 80% range. It beats both baselines below.',
    tradeoff: 'A model per series would be easier to explain, but there are 6,630 of them.',
  },
  {
    tool: 'MLflow',
    why: 'Every nightly model is registered as a new version with its parameters and accuracy, so any forecast can be traced to the model that made it.',
    tradeoff: 'Saving model files by hand loses which model made which forecast.',
  },
  {
    tool: 'LangGraph + Groq',
    why: 'The chat is a fixed graph of steps (understand, look up, choose a source, query safely, answer), each testable, running an open-weight model on Groq’s fast inference.',
    tradeoff: 'A free-form agent is quicker to build and harder to keep correct.',
  },
]

const pct = (x: number | null | undefined, digits = 1) =>
  x === null || x === undefined ? '—' : `${(100 * x).toFixed(digits)}%`

function find(
  rows: EvaluationRow[],
  model: EvaluationModel,
  scope: 'all' | 'total',
  horizon: EvaluationHorizon,
) {
  return rows.find((r) => r.model === model && r.series_scope === scope && r.horizon === horizon)
}

export function CaseStudyPage() {
  const report = useApi<EvaluationReport>(endpoints.modelEvaluation())
  const location = useLocation()

  // The footer links to sections (#evaluation): scroll there once the page has content.
  useEffect(() => {
    if (!location.hash) return
    const el = document.getElementById(location.hash.slice(1))
    if (el) el.scrollIntoView({ block: 'start' })
  }, [location.hash, report.data])

  return (
    <main className="page case-study" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1}>
        <p>
          A full-stack crime analytics platform for New York City, designed and built by{' '}
          <a href={LINKS.portfolio}>Madhavan Balaji</a>: data pipeline, forecasting models, API, AI
          assistant, website and deployment.
        </p>
      </PageHeader>

      <div className="case-links">
        <a className="case-link" href={LINKS.repo}>
          Source code on GitHub
        </a>
        <a className="case-link" href={LINKS.linkedin}>
          LinkedIn
        </a>
        <a className="case-link" href={LINKS.portfolio}>
          Portfolio
        </a>
      </div>

      <section className="card">
        <div className="card-head">
          <h2>What I built</h2>
        </div>
        <p className="case-prose">
          New York publishes every reported crime complaint since 2006. NYC Crime Intelligence turns
          that feed into an evidence-first public data product: dashboards and maps of reported
          complaints, forecasts with measured uncertainty, and an assistant whose every answer
          carries the data and query behind it. The work I designed and built:
        </p>
        <ul className="case-built">
          <li>
            <strong>Semantic analytics over NYPD data.</strong> Questions are mapped onto a semantic
            layer of measures and dimensions and compiled into deterministic SQL, rather than
            letting a model write queries freely.
          </li>
          <li>
            <strong>Evidence and claim validation.</strong> Each figure in an answer is checked
            against the rows the query returned; follow-up questions change the previous plan
            instead of starting over.
          </li>
          <li>
            <strong>Neighboring-area analysis.</strong> A Neo4j graph of precincts and neighborhoods
            answers “which areas next to this one” questions.
          </li>
          <li>
            <strong>An immutable forecast ledger.</strong> Every forecast is recorded with its model
            lineage and code version, ready to be scored against simple baselines once NYPD
            publishes the outcomes. That production scoring is built, but was paused when last
            checked on December 19, 2026; the results on this page are from held-out history.
          </li>
          <li>
            <strong>Uncertainty and privacy guardrails.</strong> Forecasts by crime type carry
            likely ranges; questions about individuals and addresses are refused; nothing predicts
            who will commit a crime.
          </li>
          <li>
            <strong>Production deployment and observability.</strong> Airflow, Spark and Iceberg
            pipelines with data-quality checks, a FastAPI backend, health and readiness checks, and
            a Cloudflare-fronted deployment, all from one Docker Compose file with tests on every
            change.
          </li>
        </ul>
        <ol className="case-decisions">
          {DECISIONS.map(([title, text]) => (
            <li key={title}>
              <h3>{title}</h3>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="card" id="evaluation">
        <Evaluation report={report.data} loading={report.loading} error={report.error} />
      </section>

      <section className="card" id="horizon-evaluation">
        <HorizonEvaluation />
      </section>

      <section className="card" id="lift">
        <Lift />
      </section>

      <section className="card" id="graph">
        <GraphExample />
      </section>

      <section className="card" id="stack">
        <div className="card-head">
          <h2>Why each technology is here</h2>
          <p className="card-sub">What each one does in this project, and what it costs.</p>
        </div>
        <dl className="case-why">
          {WHY.map((w) => (
            <div key={w.tool}>
              <dt>{w.tool}</dt>
              <dd>
                {w.why}
                <span className="case-tradeoff">{w.tradeoff}</span>
              </dd>
            </div>
          ))}
        </dl>
        <p className="card-note">
          The full list, in plain language, is on the <Link to="/architecture">Architecture</Link>{' '}
          page.
        </p>
      </section>

      <section className="card" id="responsible-use">
        <ResponsibleUse />
      </section>

      <section className="card" id="acknowledgements">
        <div className="card-head">
          <h2>Acknowledgements and inspiration</h2>
        </div>
        <p className="case-prose">
          The idea of an open crime-data dashboard with a chat assistant was inspired by
          Vigneshwarr’s <a href={LINKS.chicagoSite}>Chicago Crime Project</a> (
          <a href={LINKS.chicago}>source code</a>). Data comes from NYC Open Data, NYPD CompStat,
          the MTA and the 2020 Census; maps use OpenStreetMap. This is an independent project, not
          affiliated with the NYPD or the City of New York.
        </p>
      </section>
    </main>
  )
}

function Evaluation({
  report,
  loading,
  error,
}: {
  report?: EvaluationReport
  loading: boolean
  error?: string
}) {
  const areas = report?.areas ?? []
  const [areaType, setAreaType] = useState<AreaEvaluation['area_type']>('precinct')
  const [scope, setScope] = useState<'all' | 'total'>('all')
  const area = areas.find((a) => a.area_type === areaType) ?? areas[0]

  const head = (
    <div className="card-head">
      <h2>Model evaluation</h2>
      <p className="card-sub">
        The live crime-type model against two simpler models, all scored on the same eight weeks of
        held-out data that no model trained on, up to 49 days ahead. The pages show forecasts
        further out than that, and their daily totals come from a different model not scored here:
        see <a href="#horizon-evaluation">how far ahead the forecasts hold up</a>.
      </p>
    </div>
  )
  if (!area) {
    return (
      <>
        {head}
        {error ? (
          <StatusMessage error={error} what="the model evaluation" />
        ) : (
          <p className="status" role="status">
            {loading ? 'Loading…' : 'The evaluation appears after the next forecast run.'}
          </p>
        )}
      </>
    )
  }

  const rows = area.rows
  const best = find(rows, 'lightgbm', scope, 'all')
  const naive = find(rows, 'seasonal_naive', scope, 'all')
  const gain = best?.wape && naive?.wape ? 1 - best.wape / naive.wape : null
  const lowestWape = Math.min(...MODELS.map((m) => find(rows, m, scope, 'all')?.wape ?? Infinity))

  return (
    <>
      {head}
      <div className="case-controls">
        <Segmented
          small
          label="Area level"
          value={area.area_type}
          onChange={setAreaType}
          options={areas.map((a) => ({ value: a.area_type, label: AREA_LABEL[a.area_type] }))}
        />
        <Segmented
          small
          label="What is forecast"
          value={scope}
          onChange={setScope}
          options={[
            { value: 'all', label: 'Every crime type' },
            { value: 'total', label: 'Daily total (this model)' },
          ]}
        />
      </div>

      {gain !== null && (
        <p className="case-headline">
          {gain > 0 ? (
            <>
              The live model’s error is <strong>{pct(gain, 0)} lower</strong> than the seasonal
              naïve baseline’s
            </>
          ) : (
            <>The live model does not beat the seasonal naïve baseline here</>
          )}{' '}
          ({pct(best?.wape)} WAPE against {pct(naive?.wape)}), and its 80% range contains the actual
          count {pct(best?.coverage, 0)} of the time.
        </p>
      )}

      <div className="table-scroll table-full">
        <table className="case-table">
          <caption className="visually-hidden">
            Accuracy of three models on held-out days, {AREA_LABEL[area.area_type].toLowerCase()},{' '}
            {scope === 'all' ? 'every crime type' : 'daily total'}
          </caption>
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">MAE</th>
              <th className="num">WAPE</th>
              <th className="num">80% range covers</th>
              {HORIZONS.map((h) => (
                <th key={h.key} className="num">
                  WAPE, {h.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {MODELS.map((m) => {
              const r = find(rows, m, scope, 'all')
              const isBest = r?.wape === lowestWape
              return (
                <tr key={m} className={m === 'lightgbm' ? 'is-live' : undefined}>
                  <td>
                    <strong>{MODEL_LABEL[m].name}</strong>
                    <span className="case-model-what">{MODEL_LABEL[m].what}</span>
                  </td>
                  <td className="num">{r ? r.mae.toFixed(2) : '—'}</td>
                  <td className="num">{isBest ? <strong>{pct(r?.wape)}</strong> : pct(r?.wape)}</td>
                  <td className="num">{r?.coverage === null ? 'no range' : pct(r?.coverage, 0)}</td>
                  {HORIZONS.map((h) => (
                    <td key={h.key} className="num">
                      {pct(find(rows, m, scope, h.key)?.wape)}
                    </td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <dl className="case-defs">
        <div>
          <dt>MAE</dt>
          <dd>Average miss, in complaints per area per day.</dd>
        </div>
        <div>
          <dt>WAPE</dt>
          <dd>All misses added up, as a share of all actual complaints. Lower is better.</dd>
        </div>
        <div>
          <dt>80% range covers</dt>
          <dd>How often the actual count fell inside the likely range. The target is about 80%.</dd>
        </div>
      </dl>
      <p className="card-note">
        Held out: forecasts made each week from {formatFullDate(area.holdout_start)} to{' '}
        {formatFullDate(area.holdout_end)}, for every day after each one up to the end of the data (
        {best?.n.toLocaleString()} area-days{scope === 'all' ? ' across 17 crime series' : ''}). The
        gains are real but modest: daily crime counts per area are noisy, and much of what the model
        can know is the recent level the baseline already uses. For ranges, closer to 80% is better,
        not higher: per crime type the Poisson regression’s ranges cover about 90% because they are
        too wide on sparse series, and on daily totals they cover 64–80% because real counts vary
        more than a Poisson distribution allows. Recomputed with every nightly forecast.
      </p>
    </>
  )
}

// One-time backtest of December 23, 2026, with the served models' own code: 16 quarter-end
// cutoffs, June 2022 to March 2026, each using only complaints reported by then. Days 85-91.
const HORIZON_COVERAGE: { series: string; model: string; held: string; shown: string }[] = [
  {
    series: 'Citywide daily total',
    model: 'Recursive',
    held: '68%',
    shown: 'Point forecast only, experimental',
  },
  { series: 'Daily total for one area', model: 'Recursive', held: '78–79%', shown: 'With a range' },
  {
    series: 'Crime types, precincts and council districts',
    model: 'Direct',
    held: '84–86%',
    shown: 'With a range',
  },
  {
    series: 'Crime types, neighborhoods',
    model: 'Direct',
    held: '92%',
    shown: 'With a range, comparatively wide and experimental',
  },
]

function HorizonEvaluation() {
  return (
    <>
      <div className="card-head">
        <h2>How far ahead the forecasts hold up</h2>
        <p className="card-sub">
          A one-time backtest on December 23, 2026. NYPD data arrives quarterly, so the days shown
          can be months past the data cutoff. The forecasts were made again from 16 quarter-end
          cutoffs, June 2022 to March 2026, each using only complaints reported by that date.
        </p>
      </div>
      <p className="case-headline">
        The citywide range was meant to hold 80% of days. At 85–91 days past the cutoff it held{' '}
        <strong>68%</strong> (95% interval 57–79%), so it is no longer shown.
      </p>
      <div className="table-scroll table-full">
        <table className="case-table">
          <caption className="visually-hidden">
            Share of days inside the 80% range, 85 to 91 days past the data cutoff
          </caption>
          <thead>
            <tr>
              <th>Forecast</th>
              <th className="num">Inside range</th>
              <th>How it is shown</th>
              <th>Model</th>
            </tr>
          </thead>
          <tbody>
            {HORIZON_COVERAGE.map((r) => (
              <tr key={r.series}>
                <td>{r.series}</td>
                <td className="num">{r.held}</td>
                <td>{r.shown}</td>
                <td>{r.model}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="case-prose case-after-table">
        Showing fewer days ahead would not fix the citywide range: it held 18% of days in the first
        week and 53% at 29–56 days. It was set by comparing forecasts with the newest counts, which
        are still incomplete because some complaints are reported late. Citywide values are
        therefore an experimental expected baseline, not a calibrated interval. Direct alternatives
        had larger errors, so the model itself did not change.
      </p>
      <p className="card-note">
        In historical backtests, forecasts for the December 24–30 period tended to run high: that
        rests on four past years. These are results on past data, not measured accuracy of forecasts
        as issued.
      </p>
      <p className="card-note">
        <a href={LINKS.horizonBacktest} target="_blank" rel="noreferrer">
          Specification, original code and frozen results
        </a>{' '}
        are on GitHub, with a check that recalculates the figures above. The archived results have
        been verified; the experiment has not been rerun independently.
      </p>
    </>
  )
}

// Feature ablation: the live model retrained with feature groups removed, at four forecast dates
// (data through 31 Dec 2025, 1 Apr, 1 Jul and 30 Sep 2026) for each of the three area levels, so 12
// comparisons. Numbers from gold_ml/ablation.py --folds 4.
const ABLATION: { variant: string; all: number; total: number; better: number }[] = [
  { variant: 'Seasonal naïve baseline', all: 7.8, total: 10.2, better: 0 },
  {
    variant: 'Without calendar (weekday, month, weekend, holiday)',
    all: 1.4,
    total: 2.0,
    better: 5,
  },
  { variant: 'Without month only', all: 0.4, total: 0.6, better: 7 },
  { variant: 'Without area and crime-type identity', all: -0.4, total: -1.1, better: 9 },
  { variant: 'Without calendar and identity', all: 0.9, total: 1.7, better: 5 },
]

const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(1)}%`

function Lift() {
  return (
    <>
      <div className="card-head">
        <h2>Why not just a seasonal baseline?</h2>
        <p className="card-sub">
          The live model retrained with groups of features removed, at four forecast dates over the
          past year, for all three area levels.
        </p>
      </div>
      <p className="case-headline">
        The baseline lost all <strong>12 of 12</strong> comparisons; its error was on average{' '}
        <strong>8% higher</strong> per crime type and 10% higher on daily totals. The gap was
        largest in December (precinct daily totals: 26.3% WAPE against 22.6%), when the holiday
        weeks break the “same weekday last month” pattern.
      </p>
      <div className="table-scroll table-full">
        <table className="case-table">
          <caption className="visually-hidden">
            Change in error against the live model when features are removed
          </caption>
          <thead>
            <tr>
              <th>Compared with the live model</th>
              <th className="num">Error change, every crime type</th>
              <th className="num">Error change, daily total</th>
              <th className="num">Better than live</th>
            </tr>
          </thead>
          <tbody>
            {ABLATION.map((a) => (
              <tr key={a.variant}>
                <td>{a.variant}</td>
                <td className="num">{signed(a.all)}</td>
                <td className="num">{signed(a.total)}</td>
                <td className="num">{a.better} of 12</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="case-prose case-after-table">
        Where the lift comes from: given only the baseline’s own inputs (the same-weekday average,
        the crime type and the distance ahead), the model does no better than the baseline. The gain
        comes from combining the recent and longer-run levels with last year’s counts; each of those
        groups alone adds little because they overlap. The calendar features help on average and
        most around holidays, so they stay. Dropping the area and crime-type identity was slightly
        better in 9 of 12 runs, by under 1.1%; that is a candidate for the next retraining, not a
        change made on a result this small.
      </p>
    </>
  )
}

const GRAPH_QUERY = `MATCH (home:Precinct {id: 75})-[:ADJACENT_TO*1..2]-(p:Precinct)
WHERE p <> home
WITH home, collect(DISTINCT p) AS nearby
MATCH (:CrimeType {name: 'Robbery'})<-[:OF_TYPE]-(c:Crime)-[:IN_PRECINCT]->(p)
WHERE c.year IN [2024, 2025] AND p IN nearby
WITH home, p,
     sum(CASE c.year WHEN 2024 THEN 1 ELSE 0 END) AS robberies_2024,
     sum(CASE c.year WHEN 2025 THEN 1 ELSE 0 END) AS robberies_2025
RETURN p.name AS precinct,
       CASE WHEN (home)-[:ADJACENT_TO]-(p) THEN 1 ELSE 2 END AS borders_away,
       robberies_2024, robberies_2025, robberies_2025 - robberies_2024 AS change
ORDER BY change DESC`

function GraphExample() {
  return (
    <>
      <div className="card-head">
        <h2>Questions that cross borders</h2>
        <p className="card-sub">
          Where the graph earns its place, and the assistant answering with the query it ran.
        </p>
      </div>
      <figure className="case-figure">
        <img
          src="/images/assistant-answer.png"
          width={870}
          height={825}
          loading="lazy"
          alt="The chat assistant answering “Which precincts next to the 75th precinct saw robberies rise from 2024 to 2025?”: the 73rd (258 to 305) and the 69th (84 to 106), with the data table and the Cypher query it ran shown below the answer."
        />
        <figcaption>
          The assistant on the live site. “Next to” becomes one <code>ADJACENT_TO</code> hop in the
          query it writes, and the data and query are shown under every answer.
        </figcaption>
      </figure>
      <p className="case-prose">
        One step further:{' '}
        <em>which precincts within two borders of the 75th (East New York) saw robberies rise?</em>{' '}
        In the graph the distance is a number in the pattern, <code>*1..2</code>:
      </p>
      <div className="query-view case-query">
        <p className="query-label">Cypher</p>
        <pre>
          <code>{GRAPH_QUERY}</code>
        </pre>
      </div>
      <p className="case-prose case-after-table">
        It returns 20 precincts in about 3 seconds over five years of complaints on one laptop. Five
        rose, led by the 73rd next door (+47) and the 67th two borders away (+32); the 83rd fell
        most (−126). PostgreSQL holds no area boundaries at all: the borders are computed once from
        the city’s boundary files when the graph is built and stored as <code>ADJACENT_TO</code>{' '}
        links. To ask this in SQL I would need to load the shapes, find neighbours with a PostGIS
        self-join, and join again for every extra border.
      </p>
    </>
  )
}

export function ResponsibleUse() {
  return (
    <>
      <div className="card-head">
        <h2>Responsible use</h2>
      </div>
      <ul className="case-responsible">
        <li>
          <strong>It forecasts counts, not people.</strong> Every number is a total of reported
          complaints for an area and a day. Nothing here predicts who will commit a crime, or where
          any individual will be.
        </li>
        <li>
          <strong>Reported is not the same as happened.</strong> The data holds only crimes that
          were reported and recorded. Reporting rates differ between neighborhoods and communities,
          and police activity shapes what gets recorded, so these patterns carry those biases.
        </li>
        <li>
          <strong>Not for policing or enforcement decisions.</strong> Using these forecasts to
          decide where to patrol, whom to stop or how to judge a neighborhood would feed that bias
          back into the next year’s data. The project is a portfolio piece and a way to explore
          public data.
        </li>
        <li>
          <strong>Demographics are as recorded.</strong> Victim and suspect age, sex and race on the
          Analytics page are what the NYPD recorded, often missing, and describe incidents, not
          groups.
        </li>
        <li>
          <strong>The assistant can be wrong.</strong> Check the data and query shown under each
          answer. It won’t give details about individual victims or exact locations.
        </li>
      </ul>
      <p className="card-note">
        Data: NYC Open Data (NYPD complaints, arrests and shootings; MTA ridership; 2020 Census).
        Not affiliated with the NYPD or the City of New York.
      </p>
    </>
  )
}
