import { useState } from 'react'
import type { AnalyticsResponse } from '../api'
import { endpoints } from '../api'
import { ArrestAnalyticsCard } from '../components/ArrestAnalyticsCard'
import { CityMark } from '../components/CityMark'
import { DemographicsCard } from '../components/DemographicsCard'
import { TemporalPatternsCard } from '../components/TemporalPatternsCard'
import { useApi } from '../useApi'

// The data starts in 2006; the upper bound is generous on purpose so the
// filter keeps working as the ETL adds years (the API just matches nothing
// beyond the data's real range rather than erroring).
const FIRST_YEAR = 2006
const LAST_YEAR = new Date().getUTCFullYear()
const YEARS = Array.from({ length: LAST_YEAR - FIRST_YEAR + 1 }, (_, i) => FIRST_YEAR + i)

export function AnalyticsPage() {
  const [startYear, setStartYear] = useState(FIRST_YEAR)
  const [endYear, setEndYear] = useState(LAST_YEAR)
  const [crimeType, setCrimeType] = useState('')

  // One request feeds both cards — every panel comes from the same
  // materialized view, so splitting it would just mean more round trips.
  const analytics = useApi<AnalyticsResponse>(
    endpoints.analytics({
      start_year: startYear,
      end_year: endYear,
      crime_type: crimeType || null,
    }),
  )

  return (
    <main className="page">
      <section className="hero">
        <h1>
          <CityMark className="hero-star" />
          <span className="hero-red">Crime</span>
          <span className="hero-white">Analytics</span>
        </h1>
        <p>
          When crime happens across the week, how arrests compare with reported crime, and who it
          affects.
        </p>
      </section>

      <div className="filters">
        <label className="field">
          Years
          <select value={startYear} onChange={(e) => setStartYear(Number(e.target.value))}>
            {YEARS.filter((y) => y <= endYear).map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
          <span className="field-sep">to</span>
          <select value={endYear} onChange={(e) => setEndYear(Number(e.target.value))}>
            {YEARS.filter((y) => y >= startYear).map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </label>

        <label className="field">
          Crime type
          <select value={crimeType} onChange={(e) => setCrimeType(e.target.value)}>
            <option value="">All types</option>
            {(analytics.data?.crime_types ?? []).map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </select>
        </label>
      </div>

      <TemporalPatternsCard
        data={analytics.data}
        loading={analytics.loading}
        error={analytics.error}
      />
      <ArrestAnalyticsCard
        data={analytics.data}
        loading={analytics.loading}
        error={analytics.error}
      />
      <DemographicsCard startYear={startYear} endYear={endYear} crimeType={crimeType || null} />
    </main>
  )
}
