import { useState } from 'react'
import type { Demographics, RoleProfile, Share } from '../api'
import { endpoints } from '../api'
import { formatCount } from '../format'
import { useApi } from '../useApi'
import { StatusMessage } from './StatusMessage'

const BOROUGHS = ['Manhattan', 'Bronx', 'Brooklyn', 'Queens', 'Staten Island']
const DIMENSIONS: { key: keyof RoleProfile; label: string }[] = [
  { key: 'age_group', label: 'Age group' },
  { key: 'sex', label: 'Sex' },
  { key: 'race', label: 'Race' },
]
// Groups that are missing data, not a group of people: drawn in a recessive
// gray so the eye doesn't read them as one more category.
const MISSING = new Set(['Unknown', 'Other or not recorded'])

interface Props {
  startYear: number
  endYear: number
  crimeType: string | null
}

// One horizontal bar per group, its share of the role's complaints. A single
// series, so one fill and no legend; every row carries its label and value,
// which also makes the list its own table view. The native title is the hover
// tooltip with the exact count.
function ShareBars({ shares }: { shares: Share[] }) {
  if (!shares.length) return <p className="card-note">No complaints match these filters.</p>
  const max = Math.max(...shares.map((s) => s.share), 1)
  return (
    <ul className="share-bars">
      {shares.map((s) => (
        <li
          key={s.label}
          className={MISSING.has(s.label) ? 'is-missing' : undefined}
          title={`${s.label}: ${formatCount(s.count)} complaints (${s.share}%)`}
        >
          <span className="share-label">{s.label}</span>
          <span className="share-track" aria-hidden="true">
            <span className="share-fill" style={{ width: `${(s.share / max) * 100}%` }} />
          </span>
          <span className="share-value">{s.share.toFixed(1)}%</span>
        </li>
      ))}
    </ul>
  )
}

function RoleColumn({ title, profile }: { title: string; profile: RoleProfile }) {
  return (
    <div className="role-column">
      <h3 className="card-subhead">{title}</h3>
      {DIMENSIONS.map((d) => (
        <div key={d.key} className="share-group">
          <h4>{d.label}</h4>
          <ShareBars shares={profile[d.key]} />
        </div>
      ))}
    </div>
  )
}

// Fed by GET /api/analytics/demographics, scoped by the page's year and crime
// type filters plus its own borough filter.
export function DemographicsCard({ startYear, endYear, crimeType }: Props) {
  const [borough, setBorough] = useState('')
  const res = useApi<Demographics>(
    endpoints.demographics({
      start_year: startYear,
      end_year: endYear,
      crime_type: crimeType,
      borough: borough || null,
    }),
  )
  const data = res.data

  return (
    <section className={`card${res.loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <div className="card-head-row">
          <h2>Victim attributes and suspect descriptions as recorded</h2>
          <label className="field field-small">
            Borough
            <select value={borough} onChange={(e) => setBorough(e.target.value)}>
              <option value="">Whole city</option>
              {BOROUGHS.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p className="card-sub">
          Share of {data ? formatCount(data.complaints) : ''} complaints
          {crimeType ? ` of ${crimeType}` : ''}, {startYear}–{endYear}, by the victim&rsquo;s and
          the suspect&rsquo;s age group, sex and race as recorded by the NYPD. Suspect details are
          descriptions given by victims and witnesses, often missing, and are not arrests or
          convictions. &ldquo;Other or not recorded&rdquo; includes complaints whose victim is a
          business or the State rather than a person.
        </p>
      </div>

      {!data ? (
        <StatusMessage error={res.error} what="victim and suspect profiles" />
      ) : (
        <div className="grid-2 role-columns">
          <RoleColumn title="Victims" profile={data.victim} />
          <RoleColumn title="Suspects" profile={data.suspect} />
        </div>
      )}
    </section>
  )
}
