import type { KpiSummary } from '../api'
import { formatCount } from '../format'

const per100 = (n: number) => n.toFixed(1)

// Arrest headline numbers. Always span every crime type in the year range —
// see ArrestAnalyticsCard for why the crime-type filter doesn't apply here.
export function KpiCard({ kpis }: { kpis: KpiSummary }) {
  return (
    <>
      <div className="stat-tiles">
        <div className="stat-tile">
          <span className="stat-tile-label">Arrests per 100 complaints</span>
          <span className="stat-tile-value">{per100(kpis.arrests_per_100_complaints)}</span>
          <span className="stat-tile-sub">all crime types</span>
        </div>
        <div className="stat-tile">
          <span className="stat-tile-label">Arrests</span>
          <span className="stat-tile-value">{formatCount(kpis.total_arrests)}</span>
          <span className="stat-tile-sub">arrest records</span>
        </div>
        <div className="stat-tile">
          <span className="stat-tile-label">Complaints</span>
          <span className="stat-tile-value">{formatCount(kpis.total_complaints)}</span>
          <span className="stat-tile-sub">reported complaints</span>
        </div>
      </div>

      <div className="kpi-callouts">
        {kpis.highest_arrest_type && (
          <p>
            <span className="kpi-callout-label">Most arrests per complaint</span>
            <strong>{kpis.highest_arrest_type.crime_type}</strong>{' '}
            {per100(kpis.highest_arrest_type.arrests_per_100)} per 100 (
            {formatCount(kpis.highest_arrest_type.arrests)} arrests,{' '}
            {formatCount(kpis.highest_arrest_type.complaints)} complaints)
          </p>
        )}
        {kpis.lowest_arrest_type && (
          <p>
            <span className="kpi-callout-label">Fewest arrests per complaint</span>
            <strong>{kpis.lowest_arrest_type.crime_type}</strong>{' '}
            {per100(kpis.lowest_arrest_type.arrests_per_100)} per 100 (
            {formatCount(kpis.lowest_arrest_type.arrests)} arrests,{' '}
            {formatCount(kpis.lowest_arrest_type.complaints)} complaints)
          </p>
        )}
      </div>
    </>
  )
}
