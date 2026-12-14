import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import type { TooltipContentProps } from 'recharts'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { PlaceCandidate, PlaceProfile } from '../api'
import { endpoints } from '../api'
import { CityMark } from '../components/CityMark'
import { StatusMessage } from '../components/StatusMessage'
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

// Debounced suggestions from the city's geocoder, through the backend.
function useSuggestions(text: string): PlaceCandidate[] {
  const [items, setItems] = useState<PlaceCandidate[]>([])
  useEffect(() => {
    if (text.trim().length < 3) {
      setItems([])
      return
    }
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      fetch(endpoints.placeSearch(text.trim()), { signal: controller.signal })
        .then((r) => (r.ok ? r.json() : []))
        .then((rows: PlaceCandidate[]) => setItems(rows))
        .catch(() => undefined)
    }, 250)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [text])
  return items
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
  const [text, setText] = useState(params.get('label') ?? '')
  const [open, setOpen] = useState(false)
  const suggestions = useSuggestions(open ? text : '')
  const lat = params.get('lat')
  const lon = params.get('lon')
  const profile = useApi<PlaceProfile>(
    lat && lon ? endpoints.placeProfile(Number(lat), Number(lon)) : null,
  )
  const p = profile.data

  const choose = (c: PlaceCandidate) => {
    setText(c.label)
    setOpen(false)
    // In the URL, so a profile can be bookmarked or shared.
    setParams({ lat: String(c.lat), lon: String(c.lon), label: c.label })
  }

  return (
    <main className="page">
      <section className="hero">
        <h1>
          <CityMark className="hero-star" />
          <span className="hero-red">Your</span>
          <span className="hero-white">Area</span>
        </h1>
        <p>
          Type a New York City address to see its neighborhood&rsquo;s crime over the last year,
          compared with its borough and the city.
        </p>
      </section>

      <div className="address-search">
        <input
          type="search"
          value={text}
          placeholder="e.g. 350 5th Avenue, Manhattan"
          aria-label="NYC address"
          autoComplete="off"
          onChange={(e) => {
            setText(e.target.value)
            setOpen(true)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && suggestions[0]) choose(suggestions[0])
            if (e.key === 'Escape') setOpen(false)
          }}
        />
        {open && suggestions.length > 0 && (
          <ul className="address-suggestions" role="listbox">
            {suggestions.map((c) => (
              <li key={`${c.lat},${c.lon},${c.label}`}>
                <button type="button" onClick={() => choose(c)}>
                  {c.label}
                </button>
              </li>
            ))}
          </ul>
        )}
        <p className="card-note">
          Addresses are looked up with NYC&rsquo;s GeoSearch geocoder and are not stored.
        </p>
      </div>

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
              <div className="table-scroll">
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
                          {t.change_pct === null
                            ? 'new'
                            : `${t.change_pct > 0 ? '+' : ''}${t.change_pct.toFixed(1)}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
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
                  <h3 className="card-subhead">Forecast, next days</h3>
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
