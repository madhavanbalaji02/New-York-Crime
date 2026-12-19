import { useState } from 'react'
import { PageHeader } from '../shell/PageHeader'
import { pageMeta } from '../seo/routes.mjs'
import type { TooltipContentProps } from 'recharts'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CircleMarker, MapContainer, TileLayer, Tooltip as MapTooltip } from 'react-leaflet'
import type { Shootings, ShootingYear } from '../api'
import { endpoints } from '../api'
import { StatusMessage } from '../components/StatusMessage'
import { formatCount, formatFullDate, formatHour, formatLongDate, formatRate } from '../format'
import { useApi } from '../useApi'
import { cssVar, useTheme } from '../shell/theme'
import { ScrollRegion } from '../components/ScrollRegion'

const META = pageMeta('/shootings')

const FIRST_YEAR = 2006
const LAST_YEAR = new Date().getUTCFullYear()
const YEARS = Array.from({ length: LAST_YEAR - FIRST_YEAR + 1 }, (_, i) => FIRST_YEAR + i)
const BOROUGHS = ['Manhattan', 'Bronx', 'Brooklyn', 'Queens', 'Staten Island']
const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }
const NYC_CENTER: [number, number] = [40.705, -73.95]
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
// Two kinds of dot: a shooting in which someone was killed, and any other.
// The fatal kind is the brand red (--red); the other the neutral "actual"
// series ink (--series-actual). Literal hex: Leaflet writes these into SVG
// attributes, where CSS variables don't resolve.
// Dot colors come from the theme's tokens (read at render, after useTheme)
const dotColors = () => ({
  FATAL: cssVar('--red'),
  NON_FATAL: cssVar('--dot-neutral'),
  DOT_RING: cssVar('--card-solid'), // a surface ring between overlapping dots
})

function YearTooltip({ active, payload }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload as ShootingYear & { label: string }
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">{row.label}</div>
      <div className="chart-tooltip-row">
        <strong>{formatCount(row.incidents)}</strong>
        <span>shooting incidents</span>
      </div>
      {row.victims !== null && (
        <div className="chart-tooltip-row">
          <strong>{formatCount(row.victims)}</strong>
          <span>victims, {formatCount(row.murders ?? 0)} killed</span>
        </div>
      )}
    </div>
  )
}

function HourTooltip({ active, payload }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload as { hour: number; incidents: number }
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">
        {formatHour(row.hour)}–{formatHour((row.hour + 1) % 24)}
      </div>
      <div className="chart-tooltip-row">
        <strong>{formatCount(row.incidents)}</strong>
        <span>incidents</span>
      </div>
    </div>
  )
}

export function ShootingsPage() {
  useTheme()
  const { FATAL, NON_FATAL, DOT_RING } = dotColors()
  const [startYear, setStartYear] = useState(2016)
  const [endYear, setEndYear] = useState(LAST_YEAR)
  const [borough, setBorough] = useState('')
  const [pointsYear, setPointsYear] = useState<number | null>(null)

  const res = useApi<Shootings>(
    endpoints.shootings({
      start_year: startYear,
      end_year: endYear,
      borough: borough || null,
      points_year: pointsYear,
    }),
  )
  const data = res.data
  const throughYear = data?.data_through ? Number(data.data_through.slice(0, 4)) : null
  const yearLabel = (y: number) =>
    y === throughYear && data?.data_through
      ? `${y} (through ${formatLongDate(data.data_through)})`
      : String(y)
  const yearRows = (data?.by_year ?? []).map((y) => ({ ...y, label: yearLabel(y.year) }))
  const hourRows = (data?.by_hour ?? []).map((n, hour) => ({ hour, incidents: n }))
  const fatal = data?.points.filter((p) => (p.murders ?? 0) > 0).length ?? 0

  return (
    <main className="page" id="main">
      <PageHeader eyebrow={META.eyebrow} title={META.h1}>
        <p>
          Every NYPD-recorded shooting incident since 2006, from its own dataset
          {data?.data_through && (
            <>
              {' '}
              (through <strong>{formatFullDate(data.data_through)}</strong>)
            </>
          )}
          . Victim and death counts are published through 2024.
        </p>
      </PageHeader>

      <div className="filters">
        <label className="field">
          Years
          <select
            aria-label="From year"
            value={startYear}
            onChange={(e) => setStartYear(Number(e.target.value))}
          >
            {YEARS.filter((y) => y <= endYear).map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
          <span className="field-sep">to</span>
          <select
            aria-label="To year"
            value={endYear}
            onChange={(e) => setEndYear(Number(e.target.value))}
          >
            {YEARS.filter((y) => y >= startYear).map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Borough
          <select value={borough} onChange={(e) => setBorough(e.target.value)}>
            <option value="">Whole city</option>
            {BOROUGHS.map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>
        </label>
      </div>

      {!data ? (
        <section className="card">
          <StatusMessage error={res.error} what="shooting incidents" />
        </section>
      ) : (
        <>
          <section className={`card${res.loading ? ' is-loading' : ''}`}>
            <div className="card-head">
              <h2>Shooting incidents per year</h2>
              <p className="card-sub">
                {formatCount(data.incidents)} incidents, {startYear}–{endYear}
                {borough ? `, ${borough}` : ', whole city'}. One incident can have several victims;
                hover a year for victims and deaths (published through 2024).
              </p>
            </div>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={yearRows} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                <CartesianGrid vertical={false} stroke="var(--grid)" />
                <XAxis
                  dataKey="year"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: 'var(--axis)' }}
                />
                <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={48} />
                <Tooltip content={YearTooltip} cursor={{ fill: 'var(--grid)' }} />
                <Bar
                  dataKey="incidents"
                  fill="var(--series-actual)"
                  radius={[4, 4, 0, 0]}
                  maxBarSize={36}
                />
              </BarChart>
            </ResponsiveContainer>
          </section>

          <div className="grid-2">
            <section className={`card map-card${res.loading ? ' is-loading' : ''}`}>
              <div className="card-head">
                <div className="card-head-row">
                  <h2>Where, in {data.points_year}</h2>
                  <label className="field field-small">
                    Year
                    <select
                      value={data.points_year}
                      onChange={(e) => setPointsYear(Number(e.target.value))}
                    >
                      {YEARS.filter((y) => y <= (throughYear ?? LAST_YEAR))
                        .reverse()
                        .map((y) => (
                          <option key={y} value={y}>
                            {y}
                          </option>
                        ))}
                    </select>
                  </label>
                </div>
                <p className="card-sub">
                  {formatCount(data.points.length)} incidents, located to about 100 m.
                </p>
                <div className="chart-legend">
                  <span className="legend-item">
                    <span className="dot-key" style={{ background: FATAL }} />
                    Someone killed{data.points_year <= 2024 ? ` (${formatCount(fatal)})` : ''}
                  </span>
                  <span className="legend-item">
                    <span className="dot-key" style={{ background: NON_FATAL }} />
                    {data.points_year <= 2024 ? 'No one killed' : 'Outcome not yet published'}
                  </span>
                </div>
              </div>
              <MapContainer center={NYC_CENTER} zoom={10} scrollWheelZoom={false} className="map">
                <TileLayer url={TILE_URL} attribution={ATTRIBUTION} className="basemap" />
                {data.points.map((p, i) => (
                  <CircleMarker
                    key={`${data.points_year}-${i}`}
                    center={[p.lat, p.lon]}
                    radius={4}
                    pathOptions={{
                      color: DOT_RING,
                      weight: 1,
                      fillColor: (p.murders ?? 0) > 0 ? FATAL : NON_FATAL,
                      fillOpacity: 0.85,
                    }}
                  >
                    <MapTooltip className="map-tooltip">
                      {formatLongDate(p.date)}
                      {(p.murders ?? 0) > 0 ? `: ${p.murders} killed` : ''}
                    </MapTooltip>
                  </CircleMarker>
                ))}
              </MapContainer>
            </section>

            <section className={`card${res.loading ? ' is-loading' : ''}`}>
              <div className="card-head">
                <h2>Neighborhoods with the highest recorded shooting-incident rates</h2>
                <p className="card-sub">
                  Most shooting incidents, {startYear}–{endYear}, with the yearly rate per 100,000
                  residents (2020 Census; residential neighborhoods only).
                </p>
              </div>
              <ScrollRegion
                className="table-scroll"
                label="Neighborhoods with the highest shooting-incident rates"
              >
                <table>
                  <thead>
                    <tr>
                      <th>Neighborhood</th>
                      <th className="num">Incidents</th>
                      <th className="num">Per 100k a year</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.top_areas.map((a) => (
                      <tr key={a.nta_code}>
                        <td>
                          {a.name}
                          {a.borough && <span className="cell-note"> {a.borough}</span>}
                        </td>
                        <td className="num">{formatCount(a.incidents)}</td>
                        <td className="num">
                          {a.per_100k === null ? '—' : formatRate(a.per_100k)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </ScrollRegion>

              <h3 className="card-subhead">Time of day</h3>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={hourRows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} stroke="var(--grid)" />
                  <XAxis
                    dataKey="hour"
                    tick={AXIS_TICK}
                    tickLine={false}
                    axisLine={{ stroke: 'var(--axis)' }}
                    tickFormatter={(h: number) => (h % 6 === 0 ? formatHour(h) : '')}
                    interval={0}
                  />
                  <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={40} />
                  <Tooltip content={HourTooltip} cursor={{ fill: 'var(--grid)' }} />
                  <Bar dataKey="incidents" fill="var(--red)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </section>
          </div>
        </>
      )}
    </main>
  )
}
