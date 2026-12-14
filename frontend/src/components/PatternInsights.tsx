import type { PatternInsights as Insights } from '../api'
import { DAY_LABELS, formatCount, formatHour } from '../format'

// The headline numbers above the heatmap: totals and where the peaks fall.
export function PatternInsights({ insights }: { insights: Insights }) {
  const tiles = [
    { label: 'Total incidents', value: formatCount(insights.total_incidents), sub: 'in range' },
    {
      label: 'Peak hour',
      value: formatHour(insights.peak_hour),
      sub: `${formatCount(insights.peak_hour_count)} incidents`,
    },
    {
      label: 'Peak day',
      value: DAY_LABELS[insights.peak_day] ?? '—',
      sub: `${formatCount(insights.peak_day_count)} incidents`,
    },
    {
      label: 'Busiest slot',
      value: `${DAY_LABELS[insights.peak_slot_day] ?? '—'} ${formatHour(insights.peak_slot_hour)}`,
      sub: `${formatCount(insights.peak_slot_count)} incidents`,
    },
  ]

  return (
    <div className="stat-tiles">
      {tiles.map((tile) => (
        <div key={tile.label} className="stat-tile">
          <span className="stat-tile-label">{tile.label}</span>
          <span className="stat-tile-value">{tile.value}</span>
          <span className="stat-tile-sub">{tile.sub}</span>
        </div>
      ))}
    </div>
  )
}
