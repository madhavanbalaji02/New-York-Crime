import { Segmented } from '../components/Segmented'
import { lazy, Suspense, useMemo, useState } from 'react'
import { Link } from 'react-router'
import { PageHeader } from '../shell/PageHeader'
import type { AreaCollection, Granularity, StudioSnapshot, Trend } from '../api'
import { endpoints, GRANULARITIES } from '../api'
import { AlertsCard } from '../components/AlertsCard'
import { CompstatCard } from '../components/CompstatCard'
import type { SelectedArea } from '../components/CrimeMap'
import { CrimeTypeTable } from '../components/CrimeTypeTable'
import { ForecastStrip } from '../components/ForecastStrip'
import { forecastDays, nyToday } from '../forecast'
import { formatFullDate, formatShortDate, formatWeekday } from '../format'
import { useApi } from '../useApi'

// Leaflet (the map) and Recharts (the trend chart) are the largest libraries on this page:
// they load after the page's own code, so the header, controls and tables paint first.
const CrimeMap = lazy(() => import('../components/CrimeMap').then((m) => ({ default: m.CrimeMap })))
const TrendChart = lazy(() =>
  import('../components/TrendChart').then((m) => ({ default: m.TrendChart })),
)

function Loading({ what }: { what: string }) {
  return (
    <section className="card">
      <p className="status">Loading {what}…</p>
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
  const today = nyToday()
  const forecast = useMemo(() => forecastDays(trend.data, today), [trend.data, today])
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

  const areaLabel = area && (area.name ?? `${GRANULARITIES[granularity].singular} ${area.id}`)
  const lastUpdated = trend.data?.last_actual_date

  const changeGranularity = (next: Granularity) => {
    setGranularity(next)
    setArea(null)
  }

  return (
    <main className="page">
      <PageHeader eyebrow="Crime forecast" title="The week ahead, citywide.">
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
          These are counts of reported complaints per area, not predictions about people, and they
          carry the biases of what gets reported. Not for policing decisions.{' '}
          <Link to="/case-study#responsible-use">Responsible use</Link> ·{' '}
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
        selectedDate={mapDate}
        onSelect={setChosenDate}
      />

      <CompstatCard granularity={granularity} area={area} dataThrough={lastUpdated} />

      <Suspense fallback={<Loading what="the trend chart" />}>
        <TrendChart
          data={trend.data}
          loading={trend.loading}
          error={trend.error}
          scopeLabel={areaLabel ?? 'Whole city'}
          today={today}
        />
      </Suspense>

      <AlertsCard />
    </main>
  )
}
