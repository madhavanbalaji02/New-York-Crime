import type { AssistantHealth, QualityReport, StatsSummary, Trend } from '../api'
import { PageHeader } from '../shell/PageHeader'
import { pageMeta } from '../seo/routes.mjs'
import { endpoints } from '../api'
import { formatCompactCount, formatFullDate } from '../format'
import { useApi } from '../useApi'

const META = pageMeta('/architecture')

// How the project fits together, written for readers who aren't engineers: a left-to-right
// flow chart (top-to-bottom on narrow screens), how a chat question is answered, and the
// tech stack with one plain sentence per tool. The top row shows live facts.

interface FlowNode {
  title: string
  text: string
  tags: string[]
  live?: 'records' | 'range' | 'forecast' | 'assistant'
}

interface Stage {
  label: string
  nodes: FlowNode[]
}

const FLOW: Stage[] = [
  {
    label: 'Source',
    nodes: [
      {
        title: 'NYC Open Data',
        text: 'The NYPD publishes every reported crime complaint since 2006, every arrest and every shooting on the city’s open data portal, updated each quarter. The MTA publishes subway ridership, and the 2020 Census counts the residents of every block.',
        tags: ['Socrata API', 'MTA', 'US Census'],
        live: 'records',
      },
    ],
  },
  {
    label: 'Collect & store',
    nodes: [
      {
        title: 'Nightly collection',
        text: 'Every morning an automated schedule checks for a new NYPD release, downloads it, checks it for problems (see Data health below) and keeps a copy of the raw files.',
        tags: ['Apache Airflow', 'MinIO'],
      },
      {
        title: 'Crime database',
        text: 'All records since 2006, cleaned, placed in their neighborhood and council district, and indexed so they can be searched in a fraction of a second.',
        tags: ['PostgreSQL'],
        live: 'range',
      },
      {
        title: 'Data processing',
        text: 'Cleans and enriches the records and builds daily counts for every area and crime type.',
        tags: ['Apache Spark', 'Apache Iceberg'],
      },
    ],
  },
  {
    label: 'Learn & organise',
    nodes: [
      {
        title: 'Forecast models',
        text: 'Machine-learning models learn from past patterns to forecast how many complaints will be reported in each area in the coming days, in total and by crime type, with a daily likely range for single areas. Citywide totals are experimental point forecasts without a range.',
        tags: ['LightGBM', 'MLflow'],
        live: 'forecast',
      },
      {
        title: 'Crime graph',
        text: 'The last five years stored as a web of connections: each crime linked to its date, type and area, and each area linked to its neighbours.',
        tags: ['Neo4j'],
      },
      {
        title: 'Knowledge base',
        text: 'Plain-language notes about the data, a profile of every area and example questions, stored so the assistant can find them by meaning.',
        tags: ['BGE embeddings', 'Hugging Face TEI'],
      },
    ],
  },
  {
    label: 'Answer',
    nodes: [
      {
        title: 'Data service',
        text: 'Sends the website the numbers behind its maps, charts and forecasts, and flags precincts where a crime has risen far above its usual level.',
        tags: ['FastAPI'],
      },
      {
        title: 'AI assistant',
        text: 'Reads a question, picks the right data, runs a read-only query and writes the answer.',
        tags: ['LangGraph', 'Groq', 'MCP'],
        live: 'assistant',
      },
    ],
  },
  {
    label: 'Website',
    nodes: [
      {
        title: 'This website',
        text: 'The Forecast, Your area, Analytics, Shootings, Subway and Chat pages you use, with interactive maps and charts.',
        tags: ['React', 'Leaflet', 'Recharts', 'Vega-Lite'],
      },
    ],
  },
]

const CHAT_STEPS = [
  {
    title: 'Understand',
    text: 'Works out the crime type, place and time period, using the chat so far.',
  },
  {
    title: 'Look up',
    text: 'Finds the places you named, even misspelled, and any notes about the data.',
  },
  {
    title: 'Choose a source',
    text: 'The crime graph for the last five years, the full records for older dates, or the forecasts.',
  },
  {
    title: 'Query safely',
    text: 'Writes a database query, checks that it can only read data, and runs it.',
  },
  {
    title: 'Answer',
    text: 'Writes a short answer from the exact results, adds a chart when it helps, and shows the data and query.',
  },
]

const STACK: { group: string; items: [string, string][] }[] = [
  {
    group: 'Collecting & processing data',
    items: [
      ['Socrata API', 'The city’s data feed that the records come from.'],
      ['Apache Airflow', 'Runs every job in the right order on a daily schedule.'],
      [
        'Data quality checks',
        'Ten checks on each release (rows lost, duplicates, late reports, unnamed areas, weekly numbers arriving) before anything is forecast.',
      ],
      [
        'Shapely',
        'Works out which neighborhood and council district each crime’s location falls in.',
      ],
      ['SciPy', 'Matches each subway crime to its nearest station.'],
      ['2020 Census blocks', 'Residents of every area, for complaints per 100,000 residents.'],
      ['Apache Spark', 'Processes millions of rows at once, split across several workers.'],
      ['Apache Iceberg', 'Stores the processed data as tables that keep their history.'],
      ['MinIO', 'Keeps the raw files, like a private cloud drive.'],
    ],
  },
  {
    group: 'Databases',
    items: [
      ['PostgreSQL', 'The main database: every record, the forecasts and the chat memory.'],
      ['Neo4j', 'A graph database holding the crime graph and the knowledge base.'],
    ],
  },
  {
    group: 'Forecasting',
    items: [
      [
        'LightGBM',
        'Forecasts the daily number of reported complaints in each area, in total and by crime type, with a likely range for single areas.',
      ],
      ['MLflow', 'Keeps every trained model version with its accuracy, so the best one is used.'],
      ['pandas', 'Prepares the data the models learn from.'],
    ],
  },
  {
    group: 'AI assistant',
    items: [
      ['Groq (gpt-oss-120b)', 'The language model that reads questions and writes answers.'],
      ['LangGraph', 'Coordinates the assistant’s steps, from understanding to answering.'],
      ['Neo4j MCP server', 'A read-only gateway between the assistant and the crime graph.'],
      [
        'BGE embeddings (TEI)',
        'Turns text into numbers so notes can be found by meaning. Runs on our own server.',
      ],
      ['Langfuse', 'Records each chat anonymously so answers can be reviewed and improved.'],
    ],
  },
  {
    group: 'Website',
    items: [
      ['React + TypeScript', 'Builds the pages you see.'],
      ['Vite', 'Packages the website so it loads quickly.'],
      ['Leaflet + OpenStreetMap', 'Draws the interactive maps.'],
      ['Recharts + Vega-Lite', 'Draw the charts on the dashboards and in chat answers.'],
      ['FastAPI', 'Runs the data and chat services the pages talk to.'],
    ],
  },
  {
    group: 'Hosting & security',
    items: [
      ['Docker Compose', 'Runs each part in its own container, started with one command.'],
      ['nginx', 'Serves the website and passes requests to the right service.'],
      ['GitHub Actions', 'Tests code changes automatically.'],
    ],
  },
]

const QUALITY_LABEL: Record<string, string> = { pass: 'Pass', warn: 'Note', fail: 'Fail' }
const QUALITY_GLYPH: Record<string, string> = { pass: '✓', warn: '!', fail: '✕' }

const ASSISTANT_STATUS: Record<AssistantHealth['status'], string> = {
  ok: 'Online',
  degraded: 'Online, some parts slow',
  down: 'Offline',
}

export function ArchitecturePage() {
  const summary = useApi<StatsSummary>(endpoints.summary())
  const trend = useApi<Trend>(endpoints.trend('neighborhood', 7, null))
  const health = useApi<AssistantHealth>(endpoints.assistantHealth())
  const quality = useApi<QualityReport>(endpoints.quality())
  const checks = quality.data?.checks ?? []
  const warnings = checks.filter((c) => c.status !== 'pass').length

  const records = summary.data ? formatCompactCount(summary.data.total_crimes) : null
  const dataThrough = summary.data?.date_range_end
    ? formatFullDate(summary.data.date_range_end.slice(0, 10))
    : null
  const firstYear = summary.data?.date_range_start?.slice(0, 4) ?? '2006'
  const predicted = trend.data?.predicted
  const forecastThrough = predicted?.length
    ? formatFullDate(predicted[predicted.length - 1].date)
    : null
  const assistant = health.data
    ? { label: ASSISTANT_STATUS[health.data.status], tone: health.data.status }
    : health.error
      ? { label: 'Offline', tone: 'down' as const }
      : null

  const liveText = (live: FlowNode['live']) => {
    switch (live) {
      case 'records':
        return records && `${records} records so far`
      case 'range':
        return dataThrough && `${firstYear} to ${dataThrough}`
      case 'forecast':
        return forecastThrough && `Forecasts through ${forecastThrough}`
      case 'assistant':
        return assistant?.label
      default:
        return null
    }
  }

  return (
    <main className="page" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1}>
        <p>
          How crime records travel from the city’s data portal to this website, and the tools used
          along the way.
        </p>
      </PageHeader>

      <div className="stat-tiles arch-facts">
        <div className="stat-tile">
          <span className="stat-tile-label">Complaints on record</span>
          <span className="stat-tile-value">{records ?? '…'}</span>
          <span className="stat-tile-sub">since {firstYear}</span>
        </div>
        <div className="stat-tile">
          <span className="stat-tile-label">Data through</span>
          <span className="stat-tile-value">{dataThrough ?? '…'}</span>
          <span className="stat-tile-sub">NYPD publishes quarterly</span>
        </div>
        <div className="stat-tile">
          <span className="stat-tile-label">Forecasts through</span>
          <span className="stat-tile-value">{forecastThrough ?? '…'}</span>
          <span className="stat-tile-sub">a week ahead of today</span>
        </div>
        <div className="stat-tile">
          <span className="stat-tile-label">Chat assistant</span>
          <span className="stat-tile-value">
            {assistant ? (
              <span className="arch-status">
                <span className={`arch-dot ${assistant.tone}`} aria-hidden="true" />
                {assistant.label}
              </span>
            ) : (
              '…'
            )}
          </span>
          <span className="stat-tile-sub">checked when this page loads</span>
        </div>
      </div>

      <section className="card">
        <div className="card-head">
          <h2>How it fits together</h2>
        </div>
        <p className="card-note arch-lead">
          Data flows left to right. Everything before the website runs automatically every night.
        </p>
        <ol className="arch-flow">
          {FLOW.map((stage, i) => (
            <li key={stage.label} className="arch-stage">
              <span className="arch-stage-label">
                <span className="arch-step">{i + 1}</span>
                {stage.label}
              </span>
              <div className="arch-nodes">
                {stage.nodes.map((n) => {
                  const live = liveText(n.live)
                  return (
                    <div key={n.title} className="arch-node">
                      <h3>{n.title}</h3>
                      <p>{n.text}</p>
                      {live && <p className="arch-live">{live}</p>}
                      <ul className="arch-tags" aria-label="Tools">
                        {n.tags.map((t) => (
                          <li key={t}>{t}</li>
                        ))}
                      </ul>
                    </div>
                  )
                })}
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Data health</h2>
          <p className="card-sub">
            {quality.data?.run_at
              ? `Checked ${formatFullDate(quality.data.run_at.slice(0, 10))}, before the forecasts were made. ${
                  warnings
                    ? `${warnings} of ${checks.length} need a note`
                    : `All ${checks.length} checks pass`
                }. A failed check stops that night’s forecast, so nothing is forecast from a broken load.`
              : 'The pipeline checks each release before forecasting from it.'}
          </p>
        </div>
        {checks.length > 0 && (
          <ul className="quality-list">
            {checks.map((c) => (
              <li key={c.name} className={`quality-${c.status}`}>
                <span className="quality-badge">
                  <span aria-hidden="true">{QUALITY_GLYPH[c.status]}</span>
                  {QUALITY_LABEL[c.status]}
                </span>
                <div>
                  <h3>{c.label}</h3>
                  <p>{c.detail}</p>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <h2>How the chat assistant answers</h2>
        </div>
        <ol className="arch-steps">
          {CHAT_STEPS.map((s, i) => (
            <li key={s.title}>
              <span className="arch-step">{i + 1}</span>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>Tech stack</h2>
        </div>
        <div className="arch-stack">
          {STACK.map((g) => (
            <div key={g.group}>
              <h3 className="card-subhead">{g.group}</h3>
              <dl>
                {g.items.map(([name, what]) => (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd>{what}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      </section>
    </main>
  )
}
