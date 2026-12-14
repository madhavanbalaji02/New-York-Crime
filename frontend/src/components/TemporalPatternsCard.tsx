import type { AnalyticsResponse } from '../api'
import { PatternInsights } from './PatternInsights'
import { StatusMessage } from './StatusMessage'
import { TemporalHeatmap } from './TemporalHeatmap'

interface Props {
  data?: AnalyticsResponse
  loading: boolean
  error?: string
}

// Fed by GET /api/analytics — the heatmap and its insight tiles both respect
// the crime-type filter (unlike the arrest card below them).
export function TemporalPatternsCard({ data, loading, error }: Props) {
  const scope = data?.crime_type ?? 'All crime types'

  return (
    <section className={`card${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Temporal patterns</h2>
        <p className="card-sub">
          Incidents by hour of day and day of week — darker means more. {scope},{' '}
          {data ? `${data.start_year}–${data.end_year}` : 'loading'}.
        </p>
      </div>

      {!data ? (
        <StatusMessage error={error} what="temporal patterns" />
      ) : (
        <>
          <PatternInsights insights={data.pattern_insights} />
          <TemporalHeatmap cells={data.heatmap} />
          <p className="card-note">
            Midnight runs high partly because incidents with an unknown time are recorded at 00:00
            in the source data — about half of the 12 AM total.
          </p>
        </>
      )}
    </section>
  )
}
