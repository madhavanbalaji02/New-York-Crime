import { PageHeader } from '../shell/PageHeader'
import { useSearchParams } from 'react-router'
import type { TooltipContentProps } from 'recharts'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { PlaceCandidate, PlaceProfile } from '../api'
import { endpoints } from '../api'
import { TABLE_NOTE, countChange } from '../countChange'
import { CellChange } from '../components/CountChange'
import { PlaceSearch } from '../components/PlaceSearch'
import { StatusMessage } from '../components/StatusMessage'
import { pageMeta } from '../seo/routes.mjs'
import {
  formatCount,
  formatFullDate,
  formatMonthYear,
  formatPredicted,
  formatRate,
  formatShortDate,
  formatWeekday,
} from '../format'
import { useApi } from '../useApi'

const META = pageMeta('/area')
const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }

function MonthTooltip({ active, payload }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload as { month: string; complaints: number }
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">{formatMonthYear(`${row.month}-01`)}</div>
      <div className="chart-tooltip-row">
        <strong>{formatCount(row.complaints)}</strong>
        <span>complaints</span>
      </div>
    </div>
  )
}

function RateBars({ profile }: { profile: PlaceProfile }) {
  const max = Math.max(...profile.rates.map((r) => r.per_100k ?? 0), 1)
  return (
    <ul className="share-bars rate-bars">
      {profile.rates.map((r, i) => (
        <li key={r.scope} title={`${formatCount(r.complaints)} complaints`}>
          <span className="share-label">{r.scope}</span>
          <span className="share-track" aria-hidden="true">
            <span
              className={`share-fill${i === 0 ? ' is-focus' : ''}`}
              style={{ width: `${((r.per_100k ?? 0) / max) * 100}%` }}
            />
          </span>
          <span className="share-value">{r.per_100k === null ? '—' : formatRate(r.per_100k)}</span>
        </li>
      ))}
    </ul>
  )
}

export function AreaPage() {
  const [params, setParams] = useSearchParams()
  const lat = params.get('lat')
  const lon = params.get('lon')
  const profile = useApi<PlaceProfile>(
    lat && lon ? endpoints.placeProfile(Number(lat), Number(lon)) : null,
  )
  const p = profile.data

  const choose = (c: PlaceCandidate) => {
    // In the URL, so a profile can be bookmarked or shared.
    setParams({ lat: String(c.lat), lon: String(c.lon), label: c.label })
  }

  return (
    <main className="page" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1}>
        <p>{META.intro}</p>
      </PageHeader>

      <PlaceSearch
        key={params.get('label') ?? ''}
        initial={params.get('label') ?? ''}
        label="NYC address"
        onChoose={choose}
      />

      {lat && lon && !p && <StatusMessage error={profile.error} what="this area" />}

      {p && (
        <>
          <section className={`card${profile.loading ? ' is-loading' : ''}`}>
            <div className="card-head">
              <h2>{p.neighborhood?.name ?? 'Outside a mapped neighborhood'}</h2>
              <p className="card-sub">
                {[
                  p.borough,
                  p.precinct?.name,
                  p.council_district?.name,
                  p.neighborhood?.population
                    ? `${formatCount(p.neighborhood.population)} residents`
                    : null,
                ]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
            </div>
            <h3 className="card-subhead">
              Complaints per 100,000 residents, {formatFullDate(p.window_start)} to{' '}
              {formatFullDate(p.data_through)}
            </h3>
            <RateBars profile={p} />
            <p className="card-note">
              Rates divide by residents (2020 Census), not by the people passing through, so
              business and nightlife districts rank high. A dash: too few residents for a rate.
            </p>
          </section>

          <div className="grid-2">
            <section className="card">
              <div className="card-head">
                <h2>Most common crimes</h2>
                <p className="card-sub">Last 12 months, against the 12 before.</p>
              </div>
              <div className="table-scroll table-full">
                <table>
                  <thead>
                    <tr>
                      <th>Crime type</th>
                      <th className="num">Last 12 months</th>
                      <th className="num">Change</th>
                    </tr>
                  </thead>
                  <tbody>
                    {p.top_types.map((t) => (
                      <tr key={t.crime_type}>
                        <td>{t.crime_type}</td>
                        <td className="num">{formatCount(t.complaints)}</td>
                        <td className="num">
                          <CellChange
                            change={countChange(t.previous, t.complaints)}
                            current={t.complaints}
                            earlier="in the 12 months before"
                            showCurrent={false}
                          />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="card-note">{TABLE_NOTE}</p>
              <dl className="fact-list">
                <div>
                  <dt>Shootings, last 12 months</dt>
                  <dd>{p.shootings_12m === null ? '—' : formatCount(p.shootings_12m)}</dd>
                </div>
                {p.nearest_station && (
                  <div>
                    <dt>Nearest subway station</dt>
                    <dd>
                      {p.nearest_station.name}, {formatCount(p.nearest_station.distance_m)} m:{' '}
                      {p.nearest_station.per_million_riders === null
                        ? `${formatCount(p.nearest_station.complaints)} complaints`
                        : `${formatRate(p.nearest_station.per_million_riders)} complaints per million riders`}{' '}
                      in {p.nearest_station.year}
                    </dd>
                  </div>
                )}
              </dl>
            </section>

            <section className="card">
              <div className="card-head">
                <h2>Month by month</h2>
                <p className="card-sub">
                  Complaints in {p.neighborhood?.name ?? 'this area'}, last 24 months. The latest
                  month can be partial.
                </p>
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={p.monthly} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} stroke="var(--grid)" />
                  <XAxis
                    dataKey="month"
                    tick={AXIS_TICK}
                    tickLine={false}
                    axisLine={{ stroke: 'var(--axis)' }}
                    tickFormatter={(m: string) => (m.endsWith('-01') ? m.slice(0, 4) : '')}
                    interval={0}
                  />
                  <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={40} />
                  <Tooltip content={MonthTooltip} cursor={{ fill: 'var(--grid)' }} />
                  <Bar
                    dataKey="complaints"
                    fill="var(--series-actual)"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
              {p.forecast.length > 0 && (
                <>
                  <h3 className="card-subhead">Forecast of reported complaints, next days</h3>
                  <ul className="forecast-chips">
                    {p.forecast.map((d) => (
                      <li key={d.date}>
                        <span>
                          {formatWeekday(d.date)} {formatShortDate(d.date)}
                        </span>
                        <strong>{formatPredicted(d.predicted)}</strong>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </section>
          </div>
        </>
      )}
    </main>
  )
}
