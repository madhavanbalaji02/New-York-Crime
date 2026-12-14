import type { TooltipContentProps } from 'recharts'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Trend } from '../api'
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
}

const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }

function mergeSeries(trend: Trend): Row[] {
  const rows = new Map<string, Row>()
  for (const p of trend.actual) rows.set(p.date, { date: p.date, actual: p.count })
  for (const p of trend.predicted) {
    rows.set(p.date, { ...(rows.get(p.date) ?? { date: p.date }), predicted: p.count })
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
            <span>{isForecast ? 'Forecast' : 'Predicted'}</span>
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
        <h2>Daily crimes</h2>
        <p className="card-sub">
          {scopeLabel}, actual vs. predicted. Past predictions are one-day-ahead backtests of the
          current model; dots are forecasts past the last day of real data, through the next 7 days.
          {miss &&
            ` Average daily miss over this range: ${formatPredicted(miss.crimes)} crimes (${miss.percent.toFixed(1)}%).`}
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
              Predicted
            </span>
            <span className="legend-item">
              <span className="dot-key" style={{ background: 'var(--series-predicted)' }} />
              Forecast
            </span>
          </div>
          <ResponsiveContainer width="100%" height={340}>
            <LineChart data={rows} margin={{ top: 16, right: 16, bottom: 0, left: 0 }}>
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
                name="Predicted"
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
            </LineChart>
          </ResponsiveContainer>

          <details className="table-view">
            <summary>Show as table</summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Date</th>
                    <th className="num">Actual</th>
                    <th className="num">Predicted</th>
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
