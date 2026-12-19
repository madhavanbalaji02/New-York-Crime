import type { TooltipContentProps } from 'recharts'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ArrestByCrimeType } from '../api'
import { formatCompactCount, formatCount } from '../format'
import { ScrollRegion } from './ScrollRegion'

const AXIS_TICK = { fill: 'var(--text-muted)', fontSize: 12 }

const SERIES = [
  { key: 'complaints', label: 'Complaints', color: 'var(--series-actual)' },
  { key: 'arrests', label: 'Arrests', color: 'var(--red)' },
] as const

const per100 = (arrests: number, complaints: number) =>
  complaints ? ((arrests / complaints) * 100).toFixed(1) : '—'

function ChartTooltip({ active, payload, label }: TooltipContentProps) {
  if (!active || !payload?.length) return null
  const valueOf = (key: string) => Number(payload.find((e) => e.dataKey === key)?.value ?? 0)

  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-date">{String(label)}</div>
      {SERIES.map((s) => (
        <div key={s.key} className="chart-tooltip-row">
          <span className="line-key" style={{ background: s.color }} />
          <strong>{formatCount(valueOf(s.key))}</strong>
          <span>{s.label}</span>
        </div>
      ))}
      <div className="chart-tooltip-row">
        <span className="line-key" />
        <strong>{per100(valueOf('arrests'), valueOf('complaints'))}</strong>
        <span>arrests per 100 complaints</span>
      </div>
    </div>
  )
}

// Side-by-side bars: complaints and arrests per crime type, largest types
// first. They are two separate NYPD datasets (an arrest is not linked to a
// complaint), so the bars are not stacked as parts of one whole. Counts are
// the bar heights so volume differences stay visible; the ratio is in the
// tooltip, the table and the KPI callouts above.
export function ArrestByCrimeTypeChart({ rows }: { rows: ArrestByCrimeType[] }) {
  return (
    <>
      <div className="chart-legend">
        {SERIES.map((s) => (
          <span key={s.key} className="legend-item">
            <span className="line-key" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>

      <ResponsiveContainer width="100%" height={380}>
        <BarChart data={rows} margin={{ top: 8, right: 16, bottom: 72, left: 0 }} barGap={2}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis
            dataKey="crime_type"
            tick={AXIS_TICK}
            tickLine={false}
            axisLine={{ stroke: 'var(--axis)' }}
            interval={0}
            angle={-45}
            textAnchor="end"
            height={72}
          />
          <YAxis
            tickFormatter={formatCompactCount}
            tick={AXIS_TICK}
            tickLine={false}
            axisLine={false}
            width={52}
          />
          <Tooltip content={ChartTooltip} cursor={{ fill: 'var(--inset)' }} />
          {SERIES.map((s) => (
            <Bar key={s.key} dataKey={s.key} fill={s.color} isAnimationActive={false} />
          ))}
        </BarChart>
      </ResponsiveContainer>

      <details className="table-view">
        <summary>Show as table</summary>
        <ScrollRegion
          className="table-scroll"
          label="Complaints and arrests by crime type, as a table"
        >
          <table>
            <thead>
              <tr>
                <th>Crime type</th>
                <th className="num">Complaints</th>
                <th className="num">Arrests</th>
                <th className="num">Arrests per 100</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.crime_type}>
                  <td>{row.crime_type}</td>
                  <td className="num">{formatCount(row.complaints)}</td>
                  <td className="num">{formatCount(row.arrests)}</td>
                  <td className="num">{per100(row.arrests, row.complaints)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollRegion>
      </details>
    </>
  )
}
