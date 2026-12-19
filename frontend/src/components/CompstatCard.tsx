import type { Compstat, CompstatRow, Granularity } from '../api'
import { endpoints } from '../api'
import type { SelectedArea } from './CrimeMap'
import { formatCount, formatFullDate, formatShortDate } from '../format'
import { useApi } from '../useApi'
import { StatusMessage } from './StatusMessage'
import { ScrollRegion } from './ScrollRegion'

// Change against the same period a year earlier. The arrow and the sign carry the direction,
// so it never depends on color alone (red = more crime, green = less, as elsewhere).
function Change({ now, before }: { now: number | null; before: number | null }) {
  if (now === null || before === null) return null
  if (before === 0) {
    return <span className="compstat-change">{now === 0 ? 'no change' : 'none a year ago'}</span>
  }
  const pct = (100 * (now - before)) / before
  if (Math.abs(pct) < 0.05) return <span className="compstat-change">no change</span>
  const up = pct > 0
  return (
    <span className="compstat-change">
      <span className={up ? 'delta-up' : 'delta-down'} aria-hidden="true">
        {up ? '▲' : '▼'}
      </span>{' '}
      {up ? '+' : '−'}
      {Math.abs(pct).toFixed(pct > -10 && pct < 10 ? 1 : 0)}%
    </span>
  )
}

function Cell({ now, before }: { now: number | null; before: number | null }) {
  return (
    <td
      className="num"
      title={before === null ? undefined : `A year earlier: ${formatCount(before)}`}
    >
      <span className="compstat-value">{now === null ? '—' : formatCount(now)}</span>
      <Change now={now} before={before} />
    </td>
  )
}

function Rows({ rows }: { rows: CompstatRow[] }) {
  return (
    <>
      {rows.map((r) => (
        <tr
          key={r.category}
          className={r.category === 'Total major felonies' ? 'compstat-total' : undefined}
        >
          <th scope="row">{r.category}</th>
          <Cell now={r.week} before={r.week_prev} />
          <Cell now={r.d28} before={r.d28_prev} />
          <Cell now={r.ytd} before={r.ytd_prev} />
        </tr>
      ))}
    </>
  )
}

interface Props {
  granularity: Granularity
  area: SelectedArea | null
  dataThrough?: string | null
}

// Fed by GET /api/compstat: NYPD's weekly CompStat report, which runs weeks past the
// quarterly complaint data. CompStat is by precinct, so a selected precinct gets its own
// report; any other selection shows the city.
export function CompstatCard({ granularity, area, dataThrough }: Props) {
  const precinct = granularity === 'precinct' && area ? Number(area.id) : null
  const res = useApi<Compstat>(endpoints.compstat(precinct))
  const report = res.data?.report
  const majors = report?.rows.filter((r) => r.is_major || r.category === 'Total major felonies')
  const others = report?.rows.filter((r) => !r.is_major && r.category !== 'Total major felonies')
  const otherArea = area && granularity !== 'precinct'

  return (
    <section className={`card${res.loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Latest NYPD weekly numbers</h2>
        <p className="card-sub">
          {report ? (
            <>
              {report.area_name}, week of {formatShortDate(report.week_start)} to{' '}
              {formatShortDate(report.week_end)}, {report.week_end.slice(0, 4)}, each against the
              same period a year earlier.{' '}
            </>
          ) : null}
          NYPD’s CompStat report comes out every week, so it runs past the complaint records
          {dataThrough ? `, which end ${formatFullDate(dataThrough)}` : ''}. Figures are preliminary
          and use CompStat’s own categories, so they are shown here rather than added to the counts
          above.
          {otherArea && ' CompStat is reported by precinct: pick Precincts on the map to see one.'}
        </p>
      </div>
      {!report ? (
        res.data ? (
          <p className="card-note">No weekly report loaded yet.</p>
        ) : (
          <StatusMessage error={res.error} what="the weekly numbers" />
        )
      ) : (
        <>
          <ScrollRegion className="table-scroll table-full" label="Weekly CompStat numbers">
            <table className="compstat-table">
              <thead>
                <tr>
                  <th>Crime</th>
                  <th className="num">This week</th>
                  <th className="num">Last 28 days</th>
                  <th className="num">Year to date</th>
                </tr>
              </thead>
              <tbody>
                <Rows rows={majors ?? []} />
                <tr className="compstat-section">
                  <th colSpan={4}>Other measures</th>
                </tr>
                <Rows rows={others ?? []} />
              </tbody>
            </table>
          </ScrollRegion>
          <p className="card-note">
            “Total major felonies” is the seven crimes above it. Source:{' '}
            <a href={report.source_url} target="_blank" rel="noreferrer">
              NYPD CompStat report (PDF)
            </a>
            .
          </p>
        </>
      )}
    </section>
  )
}
