import type { TooltipContentProps } from 'recharts'
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Trend } from '../api'
import type { ForecastDay } from '../forecast'
import { formatCount, formatLongDate, formatShortDate } from '../format'
import { ScrollRegion } from './ScrollRegion'

// The overview's "next seven days": the last four weeks of observed complaints as a solid
// line, then the seven forecast days dashed with their 80% range shaded. NYPD data arrives
// quarterly, so weeks separate the two; the x axis is a sequence of days rather than a
// calendar, and the divider says where the observed data stops. The table below gives the
// exact values.

const OBSERVED_DAYS = 28
const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }

interface Row {
  date: string
  observed?: number
  forecast?: number
  range?: [number, number]
}

function weekRows(trend: Trend, days: ForecastDay[]): Row[] {
  const observed = trend.actual
    .slice(-OBSERVED_DAYS)
    .map((p) => ({ date: p.date, observed: p.count }))
  const forecast = days.map((d) => ({
    date: d.date,
    forecast: d.count,
    range: d.low !== null && d.high !== null ? ([d.low, d.high] as [number, number]) : undefined,
  }))
  return [...observed, ...forecast]
}

function WeekTooltip({ active, payload, label }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload as Row
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">{formatLongDate(String(label))}</div>
      {row.observed !== undefined && (
        <div className="chart-tooltip-row">
          <strong>{formatCount(row.observed)}</strong>
          <span>reported complaints</span>
        </div>
      )}
      {row.forecast !== undefined && (
        <div className="chart-tooltip-row">
          <strong>{formatCount(row.forecast)}</strong>
          <span>forecast</span>
        </div>
      )}
      {row.range && (
        <div className="chart-tooltip-row">
          <strong>
            {formatCount(row.range[0])}–{formatCount(row.range[1])}
          </strong>
          <span>likely range (80%)</span>
        </div>
      )}
    </div>
  )
}

export function ForecastWeekChart({ trend, days }: { trend: Trend; days: ForecastDay[] }) {
  const rows = weekRows(trend, days)
  const lastObserved = trend.last_actual_date
  return (
    <figure className="week-chart">
      <div className="chart-legend" aria-hidden="true">
        <span className="legend-item">
          <span className="line-key" style={{ background: 'var(--series-actual)' }} />
          Observed
        </span>
        <span className="legend-item">
          <span className="line-key line-key-dashed" />
          Forecast
        </span>
        <span className="legend-item">
          <span className="band-key" />
          Likely range (80%)
        </span>
      </div>
      <div className="chart-box" role="img" aria-label={chartSummary(rows, lastObserved)}>
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={rows} margin={{ top: 24, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis
              dataKey="date"
              type="category"
              tickFormatter={formatShortDate}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={{ stroke: 'var(--axis)' }}
              minTickGap={32}
            />
            <YAxis
              tickFormatter={formatCount}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={false}
              width={52}
              domain={['auto', 'auto']}
            />
            <Tooltip
              content={WeekTooltip}
              cursor={{ stroke: 'var(--text-muted)', strokeWidth: 1 }}
            />
            {lastObserved && (
              <ReferenceLine
                x={lastObserved}
                stroke="var(--axis)"
                strokeDasharray="2 3"
                label={{
                  value: 'Last observed data',
                  position: 'insideTopRight',
                  fill: 'var(--text-muted)',
                  fontSize: 12,
                }}
              />
            )}
            <Area
              dataKey="range"
              stroke="none"
              fill="var(--series-predicted)"
              fillOpacity={0.18}
              activeDot={false}
              isAnimationActive={false}
            />
            <Line
              dataKey="observed"
              stroke="var(--series-actual)"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              dataKey="forecast"
              stroke="var(--series-predicted)"
              strokeWidth={2}
              strokeDasharray="6 4"
              dot={{ r: 3, fill: 'var(--series-predicted)', stroke: 'var(--card)', strokeWidth: 2 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <details className="table-view">
        <summary>Show as table</summary>
        <ScrollRegion
          className="table-scroll"
          label="Daily complaints, observed and forecast, as a table"
        >
          <table>
            <caption className="visually-hidden">
              Daily reported complaints, observed and forecast, citywide
            </caption>
            <thead>
              <tr>
                <th scope="col">Date</th>
                <th scope="col">Kind</th>
                <th scope="col" className="num">
                  Complaints
                </th>
                <th scope="col" className="num">
                  Likely range (80%)
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.date}>
                  <th scope="row">{formatLongDate(r.date)}</th>
                  <td>{r.observed !== undefined ? 'Observed' : 'Forecast'}</td>
                  <td className="num">{formatCount((r.observed ?? r.forecast) as number)}</td>
                  <td className="num">
                    {r.range ? `${formatCount(r.range[0])}–${formatCount(r.range[1])}` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollRegion>
      </details>
    </figure>
  )
}

function chartSummary(rows: Row[], lastObserved: string | null): string {
  const obs = rows.filter((r) => r.observed !== undefined)
  const fc = rows.filter((r) => r.forecast !== undefined)
  if (!obs.length || !fc.length) return 'Daily reported complaints, citywide.'
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length
  return (
    `Daily reported complaints citywide. Observed data averages ${formatCount(avg(obs.map((r) => r.observed!)))} a day` +
    `${lastObserved ? ` through ${formatLongDate(lastObserved)}` : ''}; the forecast for ` +
    `${formatLongDate(fc[0].date)} to ${formatLongDate(fc[fc.length - 1].date)} averages ` +
    `${formatCount(avg(fc.map((r) => r.forecast!)))} a day. Exact values are in the table below.`
  )
}
