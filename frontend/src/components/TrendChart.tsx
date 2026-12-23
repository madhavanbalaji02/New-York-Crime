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
import { CITY_NOTE, isCitywide } from '../cityForecast'
import {
  formatCount,
  formatLongDate,
  formatMonthYear,
  formatPredicted,
  formatShortDate,
} from '../format'
import { StatusMessage } from './StatusMessage'

interface Row {
  date: string
  actual?: number
  predicted?: number
  // [low, high]: the 80% likely range, forecast days only.
  range?: [number, number]
}

const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }

function mergeSeries(trend: Trend): Row[] {
  const rows = new Map<string, Row>()
  for (const p of trend.actual) rows.set(p.date, { date: p.date, actual: p.count })
  for (const p of trend.predicted) {
    const row: Row = { ...(rows.get(p.date) ?? { date: p.date }), predicted: p.count }
    if (p.low != null && p.high != null) row.range = [p.low, p.high]
    rows.set(p.date, row)
  }
  return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date))
}

// Mean absolute gap between predicted and actual, over days that have both.
function averageMiss(rows: Row[]): { crimes: number; percent: number } | null {
  const both = rows.filter((r) => r.actual !== undefined && r.predicted !== undefined)
  if (both.length === 0) return null
  const miss = both.reduce((sum, r) => sum + Math.abs(r.predicted! - r.actual!), 0) / both.length
  const mean = both.reduce((sum, r) => sum + r.actual!, 0) / both.length
  return { crimes: miss, percent: mean > 0 ? (100 * miss) / mean : 0 }
}

function makeTooltip(lastActual: string | null) {
  return function TrendTooltip({ active, payload, label }: TooltipContentProps) {
    if (!active || !payload?.length) return null
    const date = String(label)
    const value = (key: string) => payload.find((entry) => entry.dataKey === key)?.value
    const actual = value('actual')
    const predicted = value('predicted')
    const range = payload[0]?.payload?.range as [number, number] | undefined
    const isForecast = lastActual !== null && date > lastActual
    return (
      <div className="chart-tooltip">
        <div className="chart-tooltip-date">{formatLongDate(date)}</div>
        {actual !== undefined && actual !== null && (
          <div className="chart-tooltip-row">
            <span className="line-key" style={{ background: 'var(--series-actual)' }} />
            <strong>{formatCount(Number(actual))}</strong>
            <span>Actual</span>
          </div>
        )}
        {predicted !== undefined && predicted !== null && (
          <div className="chart-tooltip-row">
            <span className="line-key" style={{ background: 'var(--series-predicted)' }} />
            <strong>{formatPredicted(Number(predicted))}</strong>
            <span>{isForecast ? 'Forecast' : 'Backtest'}</span>
          </div>
        )}
        {range && (
          <div className="chart-tooltip-row">
            <span className="band-key" />
            <strong>
              {formatCount(range[0])}–{formatCount(range[1])}
            </strong>
            <span>Likely range (80% target)</span>
          </div>
        )}
      </div>
    )
  }
}

interface DotProps {
  cx?: number
  cy?: number
  index?: number
  payload?: Row
}

interface Props {
  data?: Trend
  loading: boolean
  error?: string
  scopeLabel: string
  today: string
}

// Fed by GET /api/trend/{granularity}?days=…&geography_id=…
export function TrendChart({ data, loading, error, scopeLabel, today }: Props) {
  const rows = data ? mergeSeries(data) : []
  const lastActual = data?.last_actual_date ?? null
  const miss = averageMiss(rows)
  const range = data?.forecast_range ?? null
  // Citywide totals carry no range (cityForecast.ts): then no band, legend entry or column.
  const hasRange = rows.some((r) => r.range)
  // Long ranges need the year on the axis; short ones read better as day + month.
  const tickFormat = rows.length > 180 ? formatMonthYear : formatShortDate

  // Only true forecasts (past the last real data) get a dot; hundreds of dots
  // on the backtested history would bury the line.
  const forecastDot = ({ cx, cy, index, payload }: DotProps) =>
    cx === undefined ||
    cy === undefined ||
    !payload ||
    !lastActual ||
    payload.date <= lastActual ? (
      <g key={index} />
    ) : (
      <circle
        key={index}
        cx={cx}
        cy={cy}
        r={4}
        fill="var(--series-predicted)"
        stroke="var(--card)"
        strokeWidth={2}
      />
    )

  return (
    <section className={`card trend-card${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Daily reported complaints</h2>
        <p className="card-sub">
          {scopeLabel}, observed vs. modelled. Past model values are one-day-ahead backtests of the
          current model; dots are forecasts past the last day of real data, through the next 7 days.
          {miss &&
            ` Average daily miss over this period: ${formatPredicted(miss.crimes)} complaints (${miss.percent.toFixed(1)}%).`}
          {isCitywide(data) && ` ${CITY_NOTE}`}
          {range &&
            ` The shaded band is the likely range. It targets 80% coverage: its width was set from one ${range.horizon_days}-day replay of this forecast from ${formatShortDate(range.origin_date)}.`}
        </p>
      </div>

      {!data ? (
        <StatusMessage error={error} what="the trend" />
      ) : (
        <>
          <div className="chart-legend">
            <span className="legend-item">
              <span className="line-key" style={{ background: 'var(--series-actual)' }} />
              Actual
            </span>
            <span className="legend-item">
              <span className="line-key" style={{ background: 'var(--series-predicted)' }} />
              Backtest
            </span>
            <span className="legend-item">
              <span className="dot-key" style={{ background: 'var(--series-predicted)' }} />
              Forecast
            </span>
            {hasRange && (
              <span className="legend-item">
                <span className="band-key" />
                Likely range (80% target)
              </span>
            )}
          </div>
          <ResponsiveContainer width="100%" height={340}>
            <ComposedChart data={rows} margin={{ top: 16, right: 16, bottom: 0, left: 0 }}>
              <CartesianGrid vertical={false} stroke="var(--grid)" />
              <XAxis
                dataKey="date"
                tickFormatter={tickFormat}
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={{ stroke: 'var(--axis)' }}
                minTickGap={40}
              />
              <YAxis
                tickFormatter={formatCount}
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={false}
                width={48}
              />
              <Tooltip
                content={makeTooltip(lastActual)}
                cursor={{ stroke: 'var(--text-muted)', strokeWidth: 1 }}
              />
              {/* Bottom label so it can't collide with "Last data" to its left. */}
              <ReferenceLine
                x={today}
                stroke="var(--axis)"
                label={{
                  value: 'Today',
                  position: 'insideBottomRight',
                  fill: 'var(--text-muted)',
                  fontSize: 12,
                }}
              />
              {lastActual && (
                <ReferenceLine
                  x={lastActual}
                  stroke="var(--axis)"
                  label={{
                    value: 'Last data',
                    position: 'insideTopRight',
                    fill: 'var(--text-muted)',
                    fontSize: 12,
                  }}
                />
              )}
              {hasRange && (
                <Area
                  dataKey="range"
                  name="Likely range"
                  stroke="none"
                  fill="var(--series-predicted)"
                  fillOpacity={0.18}
                  activeDot={false}
                  isAnimationActive={false}
                />
              )}
              <Line
                dataKey="actual"
                name="Actual"
                stroke="var(--series-actual)"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                dataKey="predicted"
                name="Model"
                stroke="var(--series-predicted)"
                strokeWidth={1.5}
                dot={forecastDot}
                activeDot={{
                  r: 5,
                  fill: 'var(--series-predicted)',
                  stroke: 'var(--card)',
                  strokeWidth: 2,
                }}
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>

          <details className="table-view">
            <summary>Show as table</summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Date</th>
                    <th className="num">Actual</th>
                    <th className="num">Model</th>
                    {hasRange && <th className="num">Likely range</th>}
                  </tr>
                </thead>
                <tbody>
                  {[...rows].reverse().map((r) => (
                    <tr key={r.date}>
                      <td>{formatLongDate(r.date)}</td>
                      <td className="num">
                        {r.actual === undefined ? '—' : formatCount(r.actual)}
                      </td>
                      <td className="num">
                        {r.predicted === undefined ? '—' : formatPredicted(r.predicted)}
                      </td>
                      {hasRange && (
                        <td className="num">
                          {r.range ? `${formatCount(r.range[0])}–${formatCount(r.range[1])}` : '—'}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </section>
  )
}
