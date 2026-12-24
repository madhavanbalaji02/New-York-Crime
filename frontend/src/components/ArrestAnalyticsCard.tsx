import type { AnalyticsResponse } from '../api'
import { ArrestByCrimeTypeChart } from './ArrestByCrimeTypeChart'
import { KpiCard } from './KpiCard'
import { StatusMessage } from './StatusMessage'

interface Props {
  data?: AnalyticsResponse
  loading: boolean
  error?: string
}

// Fed by GET /api/analytics. Note these figures deliberately ignore the
// crime-type filter: both the highest/lowest-rate callouts and the chart are
// comparisons *across* crime types, so narrowing to one would compare it
// against itself and leave a single bar. The caption says so on screen.
export function ArrestAnalyticsCard({ data, loading, error }: Props) {
  return (
    <section className={`card${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Key performance indicators</h2>
        <p className="card-sub">
          Arrests compared with complaints across all crime types,{' '}
          {data ? `${data.start_year}–${data.end_year}` : 'loading'}. NYPD complaints carry no
          arrest flag, so this is arrests per 100 complaints from two separate datasets, not the
          share of crimes solved; it can exceed 100 for offenses mostly found through arrests
          (drugs, weapons). Not affected by the crime-type filter; these compare types against each
          other.
        </p>
      </div>

      {!data ? (
        <StatusMessage error={error} what="arrest metrics" />
      ) : (
        <>
          <KpiCard kpis={data.kpis} />
          <h3 className="card-subhead">Complaints and arrests by crime type</h3>
          <ArrestByCrimeTypeChart rows={data.arrest_by_crime_type} />
        </>
      )}
    </section>
  )
}
