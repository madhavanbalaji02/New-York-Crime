import { useState } from 'react'
import type { Granularity, StudioItem, StudioSnapshot } from '../api'
import { endpoints, GRANULARITIES } from '../api'
import { formatLongDate, formatPredicted, titleCase } from '../format'
import { useApi } from '../useApi'
import type { SelectedArea } from './CrimeMap'
import { StatusMessage } from './StatusMessage'

const KIND_ORDER = { total: 0, broad_rollup: 1, specific: 2 } as const

// Rollup rows are named like "violent_count"; specific ones like "Petit Larceny".
function crimeTypeLabel(item: StudioItem): string {
  const raw = item.crime_type ?? 'Unknown'
  if (item.crime_type_kind === 'specific') return titleCase(raw)
  return titleCase(raw.replace(/_count$/, '').replace(/_/g, ' '))
}

function range(item: StudioItem): string {
  if (item.predicted_count_low === null || item.predicted_count_high === null) return '—'
  return `${formatPredicted(item.predicted_count_low)} – ${formatPredicted(item.predicted_count_high)}`
}

const fmt = (n: number | null) => (n === null ? '—' : formatPredicted(n))

// 262 neighborhoods would otherwise render as one very long table: show a page at a time.
export const PAGE_SIZE = 20

// Fed by GET /api/studio/{area_type}, the per-crime-type predictions written by
// the separate gold_ml Spark pipeline (nyc_crime_gold_ml_dag).
export function CrimeTypeTable({
  granularity,
  area,
  totals,
  date,
}: {
  granularity: Granularity
  area: SelectedArea | null
  // The per-area totals App already fetched for the map's tooltips — reused
  // here rather than refetched. Only the per-area breakdown needs its own call.
  totals: { data?: StudioSnapshot; error?: string; loading: boolean }
  date: string | null
}) {
  const { singular, studioAreaType } = GRANULARITIES[granularity]
  const breakdown = useApi<StudioSnapshot>(
    area ? endpoints.studio(studioAreaType, { area_id: area.id, date }) : null,
  )
  const { data, error, loading } = area ? breakdown : totals

  const items = [...(data?.items ?? [])].sort((a, b) =>
    area
      ? KIND_ORDER[a.crime_type_kind ?? 'specific'] - KIND_ORDER[b.crime_type_kind ?? 'specific'] ||
        (b.predicted_count ?? 0) - (a.predicted_count ?? 0)
      : (b.predicted_count ?? 0) - (a.predicted_count ?? 0),
  )
  // Back to the first page whenever the selection changes (a new list, not the same one).
  const selection = `${granularity}|${area?.id ?? ''}|${date ?? ''}`
  const [paging, setPaging] = useState({ selection, page: 0 })
  const pageCount = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
  const page = paging.selection === selection ? Math.min(paging.page, pageCount - 1) : 0
  const goTo = (p: number) => setPaging({ selection, page: p })
  const shown = items.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)

  return (
    <section className={`card crime-types${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Forecast by crime type</h2>
        <p className="card-sub">
          {area
            ? `${area.name ?? `${singular} ${area.id}`}, broken down by crime type.`
            : `Forecast of reported complaint counts per ${singular.toLowerCase()}. Select an area for its breakdown by crime type.`}
          {data?.target_date && ` For ${formatLongDate(data.target_date)}.`}
          {area &&
            granularity === 'neighborhood' &&
            ' Crime-type ranges for neighborhoods are comparatively wide and experimental.'}
        </p>
      </div>

      {!data ? (
        <StatusMessage error={error} what="crime-type forecasts" />
      ) : items.length === 0 ? (
        <p className="status">
          No per-crime-type forecast for {date ? formatLongDate(date) : 'this selection'}. The
          gold_ml pipeline forecasts a fixed window past the latest data, so dates beyond it aren’t
          covered yet.
        </p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              {area ? (
                <tr>
                  <th>Crime type</th>
                  <th className="num">Forecast</th>
                  <th className="num">Likely range</th>
                </tr>
              ) : (
                <tr>
                  <th>{singular}</th>
                  <th className="num">Forecast</th>
                  <th className="num">Likely range</th>
                  <th>Top crime types</th>
                </tr>
              )}
            </thead>
            <tbody>
              {shown.map((item) =>
                area ? (
                  <tr key={item.crime_type} className={`kind-${item.crime_type_kind}`}>
                    <td>{crimeTypeLabel(item)}</td>
                    <td className="num">{fmt(item.predicted_count)}</td>
                    <td className="num">{range(item)}</td>
                  </tr>
                ) : (
                  <tr key={item.area_id}>
                    <td>{item.area_name ?? `${singular} ${item.area_id}`}</td>
                    <td className="num">{fmt(item.predicted_count)}</td>
                    <td className="num">{range(item)}</td>
                    <td>
                      {[
                        item.top_specific_crime_1,
                        item.top_specific_crime_2,
                        item.top_specific_crime_3,
                      ]
                        .filter((t): t is string => Boolean(t))
                        .map(titleCase)
                        .join(', ')}
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
          {pageCount > 1 && (
            <nav className="table-pager" aria-label="Forecast table pages">
              <button
                type="button"
                className="chip chip-quiet"
                onClick={() => goTo(page - 1)}
                disabled={page === 0}
              >
                Previous
              </button>
              <span aria-live="polite">
                {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, items.length)} of{' '}
                {items.length}
              </span>
              <button
                type="button"
                className="chip chip-quiet"
                onClick={() => goTo(page + 1)}
                disabled={page >= pageCount - 1}
              >
                Next
              </button>
            </nav>
          )}
        </div>
      )}
    </section>
  )
}
