import { useMemo } from 'react'
import type { HeatmapCell } from '../api'
import { colorScale } from '../colorScale'
import { DAY_LABELS, formatCount, formatHour } from '../format'
import { ScrollRegion } from './ScrollRegion'

const HOURS = Array.from({ length: 24 }, (_, h) => h)
// Every third hour only — 24 labels across the grid's width collide.
const LABELLED_HOURS = new Set([0, 3, 6, 9, 12, 15, 18, 21])

// A 7x24 grid of day x hour cells, shaded by incident count. Built as a CSS
// grid rather than a chart component: recharts has no heatmap primitive, and
// the shading reuses colorScale.ts — the same rank-based red ramp the crime
// map uses, so the two views read as one visual language.
export function TemporalHeatmap({ cells }: { cells: HeatmapCell[] }) {
  const { countAt, colorFor } = useMemo(() => {
    const byKey = new Map(cells.map((c) => [`${c.day_of_week}-${c.hour}`, c.count]))
    return {
      countAt: (day: number, hour: number) => byKey.get(`${day}-${hour}`) ?? 0,
      colorFor: colorScale(cells.map((c) => c.count)),
    }
  }, [cells])

  return (
    <ScrollRegion className="heatmap-scroll" label="Incidents by day of week and hour of day">
      <div className="heatmap" role="img" aria-label="Incidents by day of week and hour of day">
        <div className="heatmap-corner" />
        {HOURS.map((hour) => (
          <div key={`hour-${hour}`} className="heatmap-hour-label">
            {LABELLED_HOURS.has(hour) ? formatHour(hour) : ''}
          </div>
        ))}

        {DAY_LABELS.map((label, day) => [
          <div key={`day-${label}`} className="heatmap-day-label">
            {label}
          </div>,
          ...HOURS.map((hour) => {
            const count = countAt(day, hour)
            return (
              <div
                key={`${day}-${hour}`}
                className="heatmap-cell"
                style={{ background: colorFor(count) }}
                title={`${label} ${formatHour(hour)} — ${formatCount(count)} incidents`}
              />
            )
          }),
        ])}
      </div>
    </ScrollRegion>
  )
}
