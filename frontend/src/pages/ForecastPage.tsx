import { Segmented } from '../components/Segmented'
import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { Link, useLocation } from 'react-router'
import { PageHeader } from '../shell/PageHeader'
import { pageMeta } from '../seo/routes.mjs'
import type { AreaCollection, Granularity, StudioSnapshot, Trend } from '../api'
import { endpoints, GRANULARITIES } from '../api'
import { AlertsCard } from '../components/AlertsCard'
import { CompstatCard } from '../components/CompstatCard'
import type { SelectedArea } from '../components/CrimeMap'
import { CrimeTypeTable } from '../components/CrimeTypeTable'
import { ForecastStrip } from '../components/ForecastStrip'
import { forecastDays, nyToday } from '../forecast'
import { isCitywide, withoutCityRange } from '../cityForecast'
import { horizonText } from '../horizon'
import { formatFullDate, formatShortDate, formatWeekday } from '../format'
import { useApi } from '../useApi'

const META = pageMeta('/forecasts')

// Leaflet (the map) and Recharts (the trend chart) are the largest libraries on this page:
// they load after the page's own code, so the header, controls and tables paint first.
const CrimeMap = lazy(() => import('../components/CrimeMap').then((m) => ({ default: m.CrimeMap })))
const TrendChart = lazy(() =>
  import('../components/TrendChart').then((m) => ({ default: m.TrendChart })),
)

// The size of what is coming, so nothing jumps when the chart or map arrives.
function Loading({ what }: { what: string }) {
  return (
    <section className="card skeleton-host">
      <p className="visually-hidden" role="status">
        Loading {what}…
      </p>
      <div className="skeleton skeleton-chart" aria-hidden="true" />
    </section>
  )
}

const TREND_RANGES = [
  { days: 30, label: 'Last 30 days' },
  { days: 90, label: 'Last 90 days' },
  { days: 365, label: 'Last year' },
  { days: 730, label: 'Last 2 years' },
]

export function ForecastPage() {
  const [granularity, setGranularity] = useState<Granularity>('neighborhood')
  const [area, setArea] = useState<SelectedArea | null>(null)
  const [trendDays, setTrendDays] = useState(90)
  // undefined: nothing picked yet, so the map shows the first forecast day.
  // null: the user picked all-time totals.
  const [chosenDate, setChosenDate] = useState<string | null | undefined>(undefined)

  const trend = useApi<Trend>(endpoints.trend(granularity, trendDays, area?.id ?? null))
  const shownTrend = useMemo(() => withoutCityRange(trend.data), [trend.data])
  const today = nyToday()
  const forecast = useMemo(() => forecastDays(shownTrend, today), [shownTrend, today])
  const mapDate = chosenDate === undefined ? (forecast[0]?.date ?? null) : chosenDate

  // Hold the map's first request until the trend has answered, so it already
  // knows the default forecast date instead of loading all-time totals first.
  const trendSettled = trend.data !== undefined || trend.error !== undefined
  const map = useApi<AreaCollection>(trendSettled ? endpoints.map(granularity, mapDate) : null)

  // One per-area totals fetch shared by the map's hover tooltips and the
  // crime-type table's area list, instead of each fetching its own copy.
  // Follows the same date as the map, so both panels always describe the same
  // day; `date: null` (the all-time-totals view) falls back to the newest
  // forecast the pipeline has.
  const studioTotals = useApi<StudioSnapshot>(
    endpoints.studio(GRANULARITIES[granularity].studioAreaType, {
      crime_type_kind: 'total',
      date: mapDate,
    }),
  )

  // Links from the overview and the More menu name a section (#weekly, #trend): go there once
  // the data above it has arrived, so the jump lands in the right place.
  const { hash } = useLocation()
  useEffect(() => {
    if (!hash) return
    document.getElementById(hash.slice(1))?.scrollIntoView({ block: 'start' })
  }, [hash, trend.data, map.data])

  const areaLabel = area && (area.name ?? `${GRANULARITIES[granularity].singular} ${area.id}`)
  const lastUpdated = trend.data?.last_actual_date

  const changeGranularity = (next: Granularity) => {
    setGranularity(next)
    setArea(null)
  }

  return (
    <main className="page" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1}>
        <p>
          NYPD complaint data, published quarterly. Days between the latest data and today are
          forecast too
          {lastUpdated && (
            <>
              {' '}
              (real data through <strong>{formatFullDate(lastUpdated)}</strong>)
            </>
          )}
          .
        </p>
        <p className="page-header-note">
          These are forecasts of reported complaint counts per area, not of individual incidents,
          personal risk or safety, and they carry the biases of what gets reported. Not for policing
          decisions. <Link to="/case-study#responsible-use">Responsible use</Link> ·{' '}
          <Link to="/case-study#evaluation">How accurate</Link>
        </p>
      </PageHeader>

      <div className="filters">
        <Segmented
          label="Area level"
          value={granularity}
          onChange={changeGranularity}
          options={(Object.keys(GRANULARITIES) as Granularity[]).map((g) => ({
            value: g,
            label: GRANULARITIES[g].label,
          }))}
        />

        <label className="field">
          Map shows
          <select
            value={mapDate ?? 'all'}
            onChange={(e) => setChosenDate(e.target.value === 'all' ? null : e.target.value)}
          >
            {forecast.map((d) => (
              <option key={d.date} value={d.date}>
                Forecast for {formatWeekday(d.date)}, {formatShortDate(d.date)}
              </option>
            ))}
            <option value="all">All-time totals</option>
          </select>
        </label>

        <label className="field">
          Trend range
          <select value={trendDays} onChange={(e) => setTrendDays(Number(e.target.value))}>
            {TREND_RANGES.map((r) => (
              <option key={r.days} value={r.days}>
                {r.label}
              </option>
            ))}
          </select>
        </label>

        {area && (
          <button
            type="button"
            className="chip"
            onClick={() => setArea(null)}
            aria-label={`Clear selected area ${areaLabel}`}
          >
            {areaLabel}
            <span aria-hidden="true">×</span>
          </button>
        )}
      </div>
      <p className="card-note forecast-help">
        {lastUpdated && forecast.length > 0 && (
          <>
            The days shown are {horizonText(lastUpdated, forecast)} ({formatFullDate(lastUpdated)}
            ).{' '}
          </>
        )}
        Daily ranges for single areas target 80% coverage; those by crime type for neighborhoods are
        comparatively wide and experimental. Citywide totals are experimental point forecasts
        without a range. Daily ranges cannot be added to create a weekly range.{' '}
        <Link to="/case-study#horizon-evaluation">How this was tested</Link>
      </p>

      <div className="grid-2">
        <Suspense fallback={<Loading what="the map" />}>
          <CrimeMap
            data={map.data}
            dataUrl={map.dataUrl}
            loading={map.loading}
            error={map.error}
            granularity={granularity}
            date={mapDate}
            selectedId={area?.id ?? null}
            onSelect={setArea}
            studioTotals={studioTotals.data}
          />
        </Suspense>
        <CrimeTypeTable
          granularity={granularity}
          area={area}
          totals={studioTotals}
          date={mapDate}
        />
      </div>

      <ForecastStrip
        days={forecast}
        ready={trendSettled}
        loading={trend.loading}
        error={trend.error}
        scopeLabel={areaLabel ?? 'the whole city'}
        citywide={isCitywide(shownTrend)}
        selectedDate={mapDate}
        onSelect={setChosenDate}
      />

      <div id="weekly" className="anchor">
        <CompstatCard granularity={granularity} area={area} dataThrough={lastUpdated} />
      </div>

      <div id="trend" className="anchor">
        <Suspense fallback={<Loading what="the trend chart" />}>
          <TrendChart
            data={shownTrend}
            loading={trend.loading}
            error={trend.error}
            scopeLabel={areaLabel ?? 'Whole city'}
            today={today}
          />
        </Suspense>
      </div>

      <AlertsCard />
    </main>
  )
}
