import { lazy, Suspense, useMemo, useState, type ReactNode } from 'react'
import { Link, useNavigate } from 'react-router'
import type {
  AreaCollection,
  AssistantHealth,
  Compstat,
  CompstatRow,
  StudioSnapshot,
  Trend,
} from '../api'
import { endpoints } from '../api'
import type { SelectedArea } from '../components/CrimeMap'
import { PlaceSearch } from '../components/PlaceSearch'
import { StatusMessage } from '../components/StatusMessage'
import { suggestedQuestions } from '../chat/examples'
import { forecastDays, nyToday } from '../forecast'
import { CityForecastNote } from '../components/CityForecastNote'
import { withoutCityRange } from '../cityForecast'
import { horizonText } from '../horizon'
import {
  formatCount,
  formatFullDate,
  formatLongDate,
  formatRate,
  formatShortDate,
  titleCase,
} from '../format'
import { pageMeta } from '../seo/routes.mjs'
import { PageHeader } from '../shell/PageHeader'
import { useApi } from '../useApi'

// Leaflet and Recharts load after the page's own text, so the headings and figures paint first.
const CrimeMap = lazy(() => import('../components/CrimeMap').then((m) => ({ default: m.CrimeMap })))
const ForecastWeekChart = lazy(() =>
  import('../components/ForecastWeekChart').then((m) => ({ default: m.ForecastWeekChart })),
)

const META = pageMeta('/')

const TOTAL = 'Total major felonies'

// The overview: what the data says this week, the map, the next seven days, a place lookup,
// the assistant and how the site can be trusted. Each section loads its own data and shows its
// own loading or error state, so one slow request never hides the rest of the page.
export function OverviewPage() {
  const today = nyToday()
  // 28 days of observed data (counted back from the latest complaint date) plus the forecasts.
  const trend = useApi<Trend>(endpoints.trend('neighborhood', 28, null))
  const compstat = useApi<Compstat>(endpoints.compstat(null))
  const health = useApi<AssistantHealth>(endpoints.assistantHealth())
  const city = useMemo(() => withoutCityRange(trend.data), [trend.data])
  const days = useMemo(() => forecastDays(city, today), [city, today])

  return (
    <main className="page overview" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1} compact={false}>
        <p className="lede">{META.intro}</p>
        <div className="cta-row">
          <Link className="btn btn-primary" to="/area">
            Explore your area
          </Link>
          <Link className="btn btn-secondary" to="/chat">
            Ask a question
          </Link>
        </div>
      </PageHeader>

      <Freshness
        trend={trend.data}
        compstat={compstat.data}
        health={health}
        days={days.length ? days[days.length - 1].date : null}
      />

      <ThisWeek res={compstat} />
      <ExploreCity
        days={days}
        trendSettled={trend.data !== undefined || trend.error !== undefined}
      />
      <NextSevenDays trend={{ ...trend, data: city }} days={days} />
      <FindYourPlace />
      <AskSection />
      <TrustStrip />
    </main>
  )
}

function Section({
  id,
  eyebrow,
  title,
  children,
  intro,
}: {
  id: string
  eyebrow: string
  title: string
  intro?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="ov-section" aria-labelledby={`${id}-title`} id={id}>
      <div className="ov-section-head">
        <p className="eyebrow">{eyebrow}</p>
        <h2 id={`${id}-title`}>{title}</h2>
        {intro && <p className="ov-intro">{intro}</p>}
      </div>
      {children}
    </section>
  )
}

// ---- Freshness strip --------------------------------------------------------------------

function Freshness({
  trend,
  compstat,
  health,
  days,
}: {
  trend?: Trend
  compstat?: Compstat
  health: { data?: AssistantHealth; error?: string; loading: boolean }
  days: string | null
}) {
  const status = health.data
    ? health.data.status === 'ok'
      ? 'All systems operating'
      : health.data.status === 'degraded'
        ? 'Some features limited'
        : 'Assistant unavailable'
    : health.error
      ? 'Status unavailable'
      : null
  const items: [string, string | null | undefined][] = [
    ['Complaint data through', trend?.last_actual_date && formatFullDate(trend.last_actual_date)],
    ['Weekly CompStat through', compstat?.report && formatFullDate(compstat.report.week_end)],
    ['Forecasts through', days && formatFullDate(days)],
    ['System status', status],
  ]
  return (
    <dl className="freshness" aria-label="Data freshness">
      {items.map(([label, value]) => (
        <div key={label} className="freshness-item">
          <dt>{label}</dt>
          <dd>{value ?? <span className="skeleton skeleton-text" aria-label="Loading" />}</dd>
        </div>
      ))}
    </dl>
  )
}

// ---- This week in NYC (preliminary CompStat only) ----------------------------------------

function pctChange(now: number | null, before: number | null): number | null {
  if (now === null || before === null || before === 0) return null
  return (100 * (now - before)) / before
}

function ChangeText({ now, before }: { now: number | null; before: number | null }) {
  const pct = pctChange(now, before)
  if (pct === null) return <span className="delta">no comparison</span>
  if (Math.abs(pct) < 0.05) return <span className="delta">no change</span>
  const up = pct > 0
  return (
    <span className={`delta ${up ? 'delta-up' : 'delta-down'}`}>
      <span aria-hidden="true">{up ? '▲ ' : '▼ '}</span>
      {up ? 'up' : 'down'} {Math.abs(pct).toFixed(Math.abs(pct) < 10 ? 1 : 0)}%
    </span>
  )
}

function ThisWeek({ res }: { res: { data?: Compstat; error?: string; loading: boolean } }) {
  const report = res.data?.report
  const total = report?.rows.find((r) => r.category === TOTAL)
  const majors = (report?.rows ?? []).filter(
    (r): r is CompstatRow & { week: number; week_prev: number } =>
      r.is_major && r.week !== null && r.week_prev !== null,
  )
  const byDiff = [...majors].sort((a, b) => b.week - b.week_prev - (a.week - a.week_prev))
  const rise = byDiff[0] && byDiff[0].week > byDiff[0].week_prev ? byDiff[0] : null
  const last = byDiff[byDiff.length - 1]
  const fall = last && last.week < last.week_prev ? last : null

  return (
    <Section
      id="this-week"
      eyebrow="This week in NYC"
      title="The latest weekly figures."
      intro={
        report ? (
          <>
            NYPD CompStat, week of {formatShortDate(report.week_start)} to{' '}
            {formatLongDate(report.week_end)}, compared with the same week a year earlier.
            Preliminary, and kept separate from the quarterly complaint data used everywhere else.
          </>
        ) : (
          'Preliminary NYPD CompStat figures, kept separate from the quarterly complaint data.'
        )
      }
    >
      {!report ? (
        res.data ? (
          <p className="card-note">No weekly report loaded yet.</p>
        ) : res.error ? (
          <StatusMessage error={res.error} what="the weekly figures" />
        ) : (
          <div className="stat-grid" aria-hidden="true">
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="stat-card skeleton-card skeleton" />
            ))}
          </div>
        )
      ) : (
        <>
          <div className="stat-grid">
            <StatCard label="Major felonies this week" value={total?.week ?? null}>
              {total && <ChangeText now={total.week} before={total.week_prev} />}
            </StatCard>
            <StatCard label="Same week last year" value={total?.week_prev ?? null}>
              <span className="delta">{report.year - 1}</span>
            </StatCard>
            <StatCard label="Largest increase" value={rise?.week ?? null} category={rise?.category}>
              {rise ? (
                <ChangeText now={rise.week} before={rise.week_prev} />
              ) : (
                <span className="delta">no category rose</span>
              )}
            </StatCard>
            <StatCard label="Largest decrease" value={fall?.week ?? null} category={fall?.category}>
              {fall ? (
                <ChangeText now={fall.week} before={fall.week_prev} />
              ) : (
                <span className="delta">no category fell</span>
              )}
            </StatCard>
          </div>
          <p className="ov-link">
            <Link to="/forecasts#weekly">View complete weekly report</Link>
          </p>
        </>
      )}
    </Section>
  )
}

function StatCard({
  label,
  value,
  category,
  children,
}: {
  label: string
  value: number | null
  category?: string
  children?: ReactNode
}) {
  return (
    <div className="stat-card">
      <p className="stat-label">{label}</p>
      {category && <p className="stat-category">{category}</p>}
      <p className="stat-value">{value === null ? '—' : formatCount(value)}</p>
      {children}
    </div>
  )
}

// ---- Explore the city (map) ---------------------------------------------------------------

function ExploreCity({
  days,
  trendSettled,
}: {
  days: ReturnType<typeof forecastDays>
  trendSettled: boolean
}) {
  // 'recent': the latest 12 months of complaint data. Otherwise a forecast date.
  const [period, setPeriod] = useState<string>('recent')
  const [crimeType, setCrimeType] = useState<string>('')
  const [area, setArea] = useState<SelectedArea | null>(null)
  const forecastDate = period === 'recent' ? null : period
  const firstDay = days[0]?.date ?? null

  const map = useApi<AreaCollection>(
    trendSettled ? endpoints.map('neighborhood', forecastDate) : null,
  )
  // Per-area forecast totals: the tooltips, and the crime types the selector offers (each
  // area's three most common, across the city).
  const totals = useApi<StudioSnapshot>(
    firstDay
      ? endpoints.studio('neighborhood', {
          crime_type_kind: 'total',
          date: forecastDate ?? firstDay,
        })
      : null,
  )
  const typed = useApi<StudioSnapshot>(
    crimeType && forecastDate
      ? endpoints.studio('neighborhood', {
          crime_type: crimeType,
          crime_type_kind: 'specific',
          date: forecastDate,
        })
      : null,
  )

  const types = useMemo(() => {
    const seen = new Set<string>()
    for (const i of totals.data?.items ?? []) {
      for (const t of [i.top_specific_crime_1, i.top_specific_crime_2, i.top_specific_crime_3]) {
        if (t) seen.add(t)
      }
    }
    return [...seen].sort()
  }, [totals.data])

  // One crime type: the forecast for that type, per area, with the rate worked out from the
  // same residents the map uses.
  const collection = useMemo<AreaCollection | undefined>(() => {
    if (!map.data || !crimeType || !forecastDate || !typed.data) return map.data
    const byArea = new Map(typed.data.items.map((i) => [String(i.area_id), i.predicted_count ?? 0]))
    return {
      ...map.data,
      features: map.data.features.map((f) => {
        const count = byArea.get(f.properties.geography_id) ?? 0
        const pop = f.properties.population
        return {
          ...f,
          properties: {
            ...f.properties,
            crime_count: count,
            rate_per_100k: pop && pop >= 1000 ? (count / pop) * 100000 : null,
            rate_period: 'day' as const,
            source: 'prediction' as const,
          },
        }
      }),
    }
  }, [map.data, crimeType, forecastDate, typed.data])

  const selected = collection?.features.find(
    (f) => f.properties.geography_id === area?.id,
  )?.properties

  const choosePeriod = (next: string) => {
    setPeriod(next)
    if (next === 'recent') setCrimeType('')
  }
  const chooseType = (next: string) => {
    setCrimeType(next)
    if (next && period === 'recent' && firstDay) setPeriod(firstDay)
  }

  return (
    <Section
      id="explore"
      eyebrow="Explore the city"
      title="Where complaints are reported."
      intro="Reported complaints per 100,000 residents, by neighborhood. Rates divide by residents, not by the people who work in or visit an area, so business and nightlife districts rank high."
    >
      <div className="filter-row" role="group" aria-label="Map filters">
        <label className="field">
          <span className="field-label">Period</span>
          <select value={period} onChange={(e) => choosePeriod(e.target.value)}>
            <option value="recent">Latest 12 months of data</option>
            {days.map((d) => (
              <option key={d.date} value={d.date}>
                Forecast, {formatLongDate(d.date)}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span className="field-label">Crime type</span>
          <select
            value={crimeType}
            onChange={(e) => chooseType(e.target.value)}
            disabled={!types.length}
          >
            <option value="">All reported complaints</option>
            {types.map((t) => (
              <option key={t} value={t}>
                {titleCase(t)}
              </option>
            ))}
          </select>
        </label>
      </div>
      {crimeType && (
        <p className="card-note">
          Crime types come from the forecast, so the map shows one forecast day at a time.
        </p>
      )}

      <div className="explore-grid">
        <Suspense
          fallback={<div className="card map-card skeleton-map skeleton" aria-hidden="true" />}
        >
          <CrimeMap
            data={collection}
            dataUrl={`${map.dataUrl}|${crimeType}|${typed.dataUrl ?? ''}`}
            loading={map.loading || typed.loading}
            error={map.error ?? typed.error}
            granularity="neighborhood"
            date={forecastDate}
            selectedId={area?.id ?? null}
            onSelect={setArea}
            studioTotals={forecastDate && !crimeType ? totals.data : undefined}
            defaultMetric="rate"
            hint="Select an area to see its figures."
            title={
              crimeType && forecastDate
                ? `Forecast ${titleCase(crimeType).toLowerCase()} complaints, ${formatLongDate(forecastDate)}`
                : undefined
            }
          />
        </Suspense>
        <aside className="card inspector" aria-live="polite" aria-label="Selected area">
          {selected ? (
            <>
              <p className="eyebrow">{selected.borough ?? 'Neighborhood'}</p>
              <h3>{selected.name ?? selected.geography_id}</h3>
              <dl className="inspector-list">
                <div>
                  <dt>
                    {selected.source === 'prediction'
                      ? 'Forecast complaints'
                      : 'Complaints on record'}
                  </dt>
                  <dd>{formatCount(selected.crime_count)}</dd>
                </div>
                <div>
                  <dt>
                    Per 100,000 residents
                    {selected.rate_period === 'year' ? ', last 12 months' : ', that day'}
                  </dt>
                  <dd>
                    {selected.rate_per_100k == null
                      ? 'Too few residents'
                      : formatRate(selected.rate_per_100k)}
                  </dd>
                </div>
                <div>
                  <dt>Residents (2020 Census)</dt>
                  <dd>{selected.population == null ? '—' : formatCount(selected.population)}</dd>
                </div>
              </dl>
              <button type="button" className="link-button" onClick={() => setArea(null)}>
                Clear selection
              </button>
            </>
          ) : (
            <>
              <h3>Select a neighborhood</h3>
              <p className="card-note">
                Choose an area on the map, or open the table under it, to see its reported
                complaints and rate.
              </p>
            </>
          )}
          <Link className="btn btn-secondary" to="/forecasts">
            Open full explorer
          </Link>
        </aside>
      </div>
    </Section>
  )
}

// ---- The next seven days ------------------------------------------------------------------

function NextSevenDays({
  trend,
  days,
}: {
  trend: { data?: Trend; error?: string; loading: boolean }
  days: ReturnType<typeof forecastDays>
}) {
  const t = trend.data
  return (
    <Section
      id="next-seven-days"
      eyebrow="Forecast"
      title="The next seven days."
      intro="An experimental expected baseline of citywide reported complaint volume: point forecasts, not a calibrated interval."
    >
      <div className="card">
        {!t ? (
          trend.error ? (
            <StatusMessage error={trend.error} what="the forecast" />
          ) : (
            <div className="skeleton skeleton-chart" aria-hidden="true" />
          )
        ) : days.length === 0 ? (
          <p className="card-note">No forecast is available for the coming days yet.</p>
        ) : (
          <>
            <dl className="forecast-dates">
              <div>
                <dt>Data cutoff</dt>
                <dd>{t.last_actual_date ? formatFullDate(t.last_actual_date) : '—'}</dd>
              </div>
              <div>
                <dt>Forecast window</dt>
                <dd>
                  {formatShortDate(days[0].date)} to {formatFullDate(days[days.length - 1].date)}
                </dd>
              </div>
              {t.last_actual_date && (
                <div>
                  <dt>Forecast horizon</dt>
                  <dd>{horizonText(t.last_actual_date, days)}</dd>
                </div>
              )}
            </dl>
            <Suspense fallback={<div className="skeleton skeleton-chart" aria-hidden="true" />}>
              <ForecastWeekChart trend={t} days={days} />
            </Suspense>
            <CityForecastNote days={days} />
            <p className="card-note">
              Citywide reported complaints per day, not individual crimes or people. NYPD publishes
              complaint data quarterly, so weeks separate the last observed day from the forecast.
            </p>
          </>
        )}
        <Link className="btn btn-secondary" to="/forecasts">
          Explore forecasts
        </Link>
      </div>
    </Section>
  )
}

// ---- Find your place ----------------------------------------------------------------------

function FindYourPlace() {
  const navigate = useNavigate()
  return (
    <Section
      id="find-your-place"
      eyebrow="Find your place"
      title="Look up a neighborhood."
      intro="Look up a neighborhood or address to explore its reported-crime statistics."
    >
      <PlaceSearch
        large
        label="NYC address"
        onChoose={(c) =>
          navigate(
            `/area?${new URLSearchParams({ lat: String(c.lat), lon: String(c.lon), label: c.label })}`,
          )
        }
      />
    </Section>
  )
}

// ---- Ask ----------------------------------------------------------------------------------

function AskSection() {
  const navigate = useNavigate()
  // The question travels in the router's state, never the URL, so it isn't logged or shared.
  const ask = (q: string) => navigate('/chat', { state: { draft: q } })
  return (
    <Section
      id="ask"
      eyebrow="Ask"
      title="Ask a question. See the evidence."
      intro="Answers are checked against the returned data and include their supporting figures and query."
    >
      <ul className="question-list">
        {suggestedQuestions(nyToday()).map((q) => (
          <li key={q}>
            <button type="button" className="question-chip" onClick={() => ask(q)}>
              {q}
            </button>
          </li>
        ))}
      </ul>
      <Link className="btn btn-primary" to="/chat">
        Open the assistant
      </Link>
    </Section>
  )
}

// ---- Trust strip --------------------------------------------------------------------------

const TRUST = [
  ['Read-only data access', 'The assistant’s database account can read but never change data.'],
  [
    'Answers checked against results',
    'Figures in an answer are checked against the query result before it is shown.',
  ],
  [
    'Forecasts evaluated against baselines',
    'Each model is scored against simple baselines on held-out days.',
  ],
  ['No individual predictions', 'Forecasts are complaint counts per area, never about people.'],
]

function TrustStrip() {
  return (
    <section className="trust-strip" aria-labelledby="trust-title">
      <h2 id="trust-title" className="visually-hidden">
        How this site can be trusted
      </h2>
      <ul>
        {TRUST.map(([title, body]) => (
          <li key={title}>
            <strong>{title}</strong>
            <span>{body}</span>
          </li>
        ))}
      </ul>
      <Link to="/case-study#responsible-use">Methods and limitations</Link>
    </section>
  )
}
