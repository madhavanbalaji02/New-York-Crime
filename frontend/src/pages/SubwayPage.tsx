import { useMemo, useState } from 'react'
import { PageHeader } from '../shell/PageHeader'
import type { TooltipContentProps } from 'recharts'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CircleMarker, MapContainer, TileLayer, Tooltip as MapTooltip } from 'react-leaflet'
import type { Subway, SubwayStation, SubwayYear } from '../api'
import { endpoints } from '../api'
import { colorScale } from '../colorScale'
import { StatusMessage } from '../components/StatusMessage'
import { formatCompactCount, formatCount, formatRate } from '../format'
import { useApi } from '../useApi'
import { cssVar, useTheme } from '../shell/theme'

const BOROUGHS = ['Manhattan', 'Bronx', 'Brooklyn', 'Queens']
const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }
const NYC_CENTER: [number, number] = [40.72, -73.93]
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
// Literal hex (Leaflet writes SVG attributes, where CSS variables don't resolve).

type SortKey = 'rate' | 'complaints'

function YearTooltip({ active, payload }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const y = payload[0].payload as SubwayYear
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">
        {y.year}
        {y.months < 12 ? ` (${y.months} months)` : ''}
      </div>
      <div className="chart-tooltip-row">
        <strong>{y.per_million_riders === null ? '—' : formatRate(y.per_million_riders)}</strong>
        <span>complaints per million riders</span>
      </div>
      <div className="chart-tooltip-row">
        <strong>{formatCount(y.complaints)}</strong>
        <span>complaints, {formatCompactCount(y.ridership)} riders</span>
      </div>
    </div>
  )
}

// Dot area grows with complaints (radius with the square root), 3-14 px.
const radius = (n: number, max: number) => 3 + 11 * Math.sqrt(n / Math.max(max, 1))

export function SubwayPage() {
  useTheme()
  // Stations under the ridership floor have no rate: a recessive gray. The ring is the
  // card surface, a gap between overlapping dots.
  const NO_RATE = cssVar('--no-rate')
  const DOT_RING = cssVar('--card-solid')
  const [year, setYear] = useState<number | null>(null)
  const [borough, setBorough] = useState('')
  const [sort, setSort] = useState<SortKey>('rate')
  const res = useApi<Subway>(endpoints.subway({ year, borough: borough || null }))
  const data = res.data

  const rated = useMemo(
    () => (data?.stations ?? []).filter((s) => s.per_million_riders !== null),
    [data],
  )
  const colorFor = useMemo(
    () => colorScale(rated.map((s) => s.per_million_riders as number)),
    [rated],
  )
  const maxComplaints = Math.max(...(data?.stations ?? []).map((s) => s.complaints), 1)
  const fill = (s: SubwayStation) =>
    s.per_million_riders === null ? NO_RATE : colorFor(s.per_million_riders)
  const rows = [...(sort === 'rate' ? rated : (data?.stations ?? []))]
    .sort((a, b) =>
      sort === 'rate'
        ? (b.per_million_riders ?? 0) - (a.per_million_riders ?? 0)
        : b.complaints - a.complaints,
    )
    .slice(0, 25)
  const current = data?.by_year.find((y) => y.year === data.year)

  return (
    <main className="page">
      <PageHeader eyebrow="Subway crime" title="Crime per million riders.">
        <p>
          Crime reported in the subway per million riders, by station: NYPD complaints matched to
          the nearest station, MTA ridership from turnstile and OMNY counts.
        </p>
      </PageHeader>

      <div className="filters">
        <label className="field">
          Year
          <select
            value={data?.year ?? ''}
            onChange={(e) => setYear(Number(e.target.value))}
            disabled={!data}
          >
            {[...(data?.years ?? [])].reverse().map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Borough
          <select value={borough} onChange={(e) => setBorough(e.target.value)}>
            <option value="">Whole system</option>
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
          <StatusMessage error={res.error} what="subway crime" />
        </section>
      ) : (
        <>
          <section className={`card${res.loading ? ' is-loading' : ''}`}>
            <div className="card-head">
              <h2>Subway complaints per million riders</h2>
              <p className="card-sub">
                {borough || 'Whole system'}, each year since 2018
                {current && current.months < 12
                  ? ` (${data.year} covers ${current.months} months: NYPD data lags the MTA's)`
                  : ''}
                . Subway complaints nearly doubled in 2024. Complaint counts rise with enforcement
                as well as with crime, so compare years with care.
              </p>
            </div>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={data.by_year} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                <CartesianGrid vertical={false} stroke="var(--grid)" />
                <XAxis
                  dataKey="year"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: 'var(--axis)' }}
                />
                <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} width={40} />
                <Tooltip content={YearTooltip} cursor={{ fill: 'var(--grid)' }} />
                <Bar
                  dataKey="per_million_riders"
                  fill="var(--series-actual)"
                  radius={[4, 4, 0, 0]}
                  maxBarSize={40}
                />
              </BarChart>
            </ResponsiveContainer>
          </section>

          <div className="grid-2">
            <section className={`card map-card${res.loading ? ' is-loading' : ''}`}>
              <div className="card-head">
                <h2>Stations, {data.year}</h2>
                <p className="card-sub">
                  Dot size: complaints. Color: complaints per million riders, darker is higher.
                  Gray: under {formatCompactCount(data.min_ridership)} riders that year, too few for
                  a fair rate.
                </p>
              </div>
              <MapContainer center={NYC_CENTER} zoom={11} scrollWheelZoom={false} className="map">
                <TileLayer url={TILE_URL} attribution={ATTRIBUTION} className="basemap" />
                {[...data.stations]
                  .sort((a, b) => b.complaints - a.complaints)
                  .map((s) => (
                    <CircleMarker
                      key={`${data.year}-${s.station_complex_id}`}
                      center={[s.lat, s.lon]}
                      radius={radius(s.complaints, maxComplaints)}
                      pathOptions={{
                        color: DOT_RING,
                        weight: 2,
                        fillColor: fill(s),
                        fillOpacity: 0.9,
                      }}
                    >
                      <MapTooltip className="map-tooltip">
                        <strong>{s.name}</strong>
                        <br />
                        {formatCount(s.complaints)} complaints, {formatCompactCount(s.ridership)}{' '}
                        riders
                        <br />
                        {s.per_million_riders === null
                          ? 'Too few riders for a rate'
                          : `${formatRate(s.per_million_riders)} per million riders`}
                      </MapTooltip>
                    </CircleMarker>
                  ))}
              </MapContainer>
            </section>

            <section className={`card${res.loading ? ' is-loading' : ''}`}>
              <div className="card-head">
                <div className="card-head-row">
                  <h2>Stations ranked</h2>
                  <div className="segmented segmented-small" role="group" aria-label="Rank by">
                    <button
                      type="button"
                      aria-pressed={sort === 'rate'}
                      onClick={() => setSort('rate')}
                    >
                      Per rider
                    </button>
                    <button
                      type="button"
                      aria-pressed={sort === 'complaints'}
                      onClick={() => setSort('complaints')}
                    >
                      Count
                    </button>
                  </div>
                </div>
                <p className="card-sub">
                  Top 25. End-of-line stations (Coney Island, Broadway Junction) rank high partly
                  because people are taken off trains there, so crimes from the whole line are
                  reported at them.
                </p>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Station</th>
                      <th className="num">Complaints</th>
                      <th className="num">Riders</th>
                      <th className="num">Per million</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((s) => (
                      <tr key={s.station_complex_id}>
                        <td>
                          {s.name}
                          {s.borough && <span className="cell-note"> {s.borough}</span>}
                        </td>
                        <td className="num">{formatCount(s.complaints)}</td>
                        <td className="num">{formatCompactCount(s.ridership)}</td>
                        <td className="num">
                          {s.per_million_riders === null ? '—' : formatRate(s.per_million_riders)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}
    </main>
  )
}
