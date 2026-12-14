import { useState } from 'react'
import type { Alerts, AlertScope } from '../api'
import { endpoints } from '../api'
import { formatCount, formatFullDate } from '../format'
import { useApi } from '../useApi'
import { StatusMessage } from './StatusMessage'

// Four small bars per row: the same 90 days three, two and one year ago (muted),
// then this year (accent). One series in time order, so no legend; the numbers
// beside it and the title tooltip carry the values.
function WindowBars({
  history,
  observed,
  end,
}: {
  history: number[]
  observed: number
  end: string
}) {
  const year = Number(end.slice(0, 4))
  const values = [...history].reverse().concat(observed)
  const max = Math.max(...values, 1)
  return (
    <span className="window-bars" aria-hidden="true">
      {values.map((v, i) => (
        <span
          key={i}
          className={i === values.length - 1 ? 'is-now' : undefined}
          style={{ height: `${Math.max((v / max) * 100, 3)}%` }}
          title={`${year - (values.length - 1 - i)}: ${formatCount(v)}`}
        />
      ))}
    </span>
  )
}

export function AlertsCard() {
  const [scope, setScope] = useState<AlertScope>('reported')
  const res = useApi<Alerts>(endpoints.alerts(scope))
  const data = res.data

  return (
    <section className={`card${res.loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <div className="card-head-row">
          <h2>Unusual increases, last 90 days</h2>
          <div className="segmented segmented-small" role="group" aria-label="Offenses">
            <button
              type="button"
              aria-pressed={scope === 'reported'}
              onClick={() => setScope('reported')}
            >
              Crimes with victims
            </button>
            <button type="button" aria-pressed={scope === 'all'} onClick={() => setScope('all')}>
              All offenses
            </button>
          </div>
        </div>
        <p className="card-sub">
          {data ? (
            <>
              {formatFullDate(data.window_start)} to {formatFullDate(data.window_end)}, against the
              same 90 days in each of the {data.baseline_years} years before.{' '}
            </>
          ) : null}
          Listed when a precinct's count is at least 1.5× its usual level, 15 or more, and too high
          to be chance (Poisson p &lt; 0.001
          {data ? `; ${formatCount(data.tested)} precinct and crime pairs checked` : ''}).
          {scope === 'all' &&
            ' Drug, fare-evasion and traffic offenses rise when police make more stops, so a jump there often means more enforcement, not more crime.'}
        </p>
      </div>

      {res.error ? (
        <StatusMessage error={res.error} what="alerts" />
      ) : data && !data.alerts.length ? (
        <p className="card-note">Nothing stands out: every precinct is within its usual range.</p>
      ) : data ? (
        <div className="table-scroll table-full">
          <table>
            <thead>
              <tr>
                <th>Precinct</th>
                <th>Crime type</th>
                <th className="num">Last 90 days</th>
                <th className="num">Usual</th>
                <th className="num">Change</th>
                <th>Past 3 years, then now</th>
              </tr>
            </thead>
            <tbody>
              {data.alerts.map((a) => (
                <tr key={`${a.precinct}-${a.crime_type}`}>
                  <td>
                    {a.precinct_name}
                    {a.borough && <span className="cell-note"> {a.borough}</span>}
                  </td>
                  <td>{a.crime_type}</td>
                  <td className="num">{formatCount(a.observed)}</td>
                  <td className="num">{a.expected.toFixed(0)}</td>
                  <td className="num">{a.ratio === null ? 'new' : `${a.ratio.toFixed(1)}×`}</td>
                  <td>
                    <WindowBars history={a.history} observed={a.observed} end={data.window_end} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {data && data.skipped_precincts.length > 0 && (
        <p className="card-note">
          Not checked: precinct {data.skipped_precincts.join(', ')}, new or redrawn, so it has no
          comparable past.
        </p>
      )}
    </section>
  )
}
