import type { FeatureCollection, Geometry } from 'geojson'

// The backend's area types, passed straight into /api/map, /api/trend and
// /api/studio URLs. Neighborhoods are the city's 2020 NTAs (ids like "BK0101").
export type Granularity = 'neighborhood' | 'precinct' | 'council_district'

export const GRANULARITIES: Record<
  Granularity,
  { label: string; singular: string; studioAreaType: string }
> = {
  neighborhood: {
    label: 'Neighborhoods',
    singular: 'Neighborhood',
    studioAreaType: 'neighborhood',
  },
  precinct: {
    label: 'Precincts',
    singular: 'Precinct',
    studioAreaType: 'precinct',
  },
  council_district: {
    label: 'Council districts',
    singular: 'Council district',
    studioAreaType: 'council_district',
  },
}

export interface AreaProperties {
  geography_id: string
  geography_type: Granularity
  name: string | null
  borough: string | null
  crime_count: number
  // 2020 Census residents; null when the boundary file predates populations.
  population: number | null
  // Crimes per 100,000 residents, per `rate_period`; null for areas with too
  // few residents for a rate to mean anything (parks, airports, cemeteries).
  rate_per_100k: number | null
  rate_period: 'day' | 'year'
  source: 'historical' | 'prediction'
}

export type AreaCollection = FeatureCollection<Geometry, AreaProperties>

export interface TrendPoint {
  date: string
  count: number
  // 80% likely range, on forecast days past the real data.
  low?: number | null
  high?: number | null
}

export interface ForecastRange {
  coverage: number
  horizon_days: number
  origin_date: string
}

export interface Trend {
  granularity: Granularity
  geography_id: string | null
  last_actual_date: string | null
  actual: TrendPoint[]
  predicted: TrendPoint[]
  forecast_range?: ForecastRange | null
}

export interface StudioItem {
  area_id: string | null
  area_name: string | null
  crime_type: string | null
  crime_type_kind: 'specific' | 'broad_rollup' | 'total' | null
  predicted_count: number | null
  predicted_count_low: number | null
  predicted_count_high: number | null
  /**
   * @deprecated Percentile rank of predicted complaints, still returned by the API for
   * compatibility. Not shown: it is not a measure of safety (parks, cemeteries, airports and
   * Rikers Island score highest because few complaints are reported there). Do not display it.
   */
  safety_score?: number | null
  // Broad categories ("property_count", "violent_count", ...).
  top_crime_1: string | null
  top_crime_2: string | null
  top_crime_3: string | null
  // Specific types ("Petit Larceny", "Robbery", ...).
  top_specific_crime_1: string | null
  top_specific_crime_2: string | null
  top_specific_crime_3: string | null
  target_date: string | null
}

export interface StudioSnapshot {
  area_type: string
  target_date: string | null
  count: number
  items: StudioItem[]
}

// --- Analytics page -------------------------------------------------------

export interface HeatmapCell {
  day_of_week: number // 0=Sunday .. 6=Saturday (see DAY_LABELS in format.ts)
  hour: number // 0-23
  count: number
}

export interface PatternInsights {
  total_incidents: number
  peak_hour: number
  peak_hour_count: number
  peak_day: number
  peak_day_count: number
  peak_slot_day: number
  peak_slot_hour: number
  peak_slot_count: number
}

// NYPD complaints carry no arrest flag, so arrests (a separate dataset) are
// compared with complaints of the same type and years: arrests per 100
// complaints. A ratio of two counts, not a clearance rate — it can exceed 100.
export interface CrimeTypeArrestRate {
  crime_type: string
  arrests_per_100: number
  arrests: number
  complaints: number
}

export interface KpiSummary {
  arrests_per_100_complaints: number
  total_arrests: number
  total_complaints: number
  highest_arrest_type: CrimeTypeArrestRate | null
  lowest_arrest_type: CrimeTypeArrestRate | null
}

export interface ArrestByCrimeType {
  crime_type: string
  complaints: number
  arrests: number
}

export interface AnalyticsResponse {
  start_year: number
  end_year: number
  // Scopes heatmap/pattern_insights only — the KPI and arrest-by-type figures
  // are cross-type comparisons and always span every type in the year range.
  crime_type: string | null
  crime_types: string[]
  heatmap: HeatmapCell[]
  pattern_insights: PatternInsights
  kpis: KpiSummary
  arrest_by_crime_type: ArrestByCrimeType[]
}

// --- Architecture page ----------------------------------------------------

export interface StatsSummary {
  total_crimes: number
  top_offense_types: { offense_type: string; count: number }[]
  date_range_start: string | null
  date_range_end: string | null
}

export interface AssistantHealth {
  status: 'ok' | 'degraded' | 'down'
  checks: Record<string, boolean>
  // Whether a new question can reach a model now (the free AI quota), and if not, when.
  ai?: { available: boolean; retry_after: number | null; message: string | null }
}

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? ''

function buildUrl(path: string, params: Record<string, string | number | null | undefined> = {}) {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined) query.set(key, String(value))
  }
  const qs = query.toString()
  return `${BASE_URL}${path}${qs ? `?${qs}` : ''}`
}

export interface Share {
  label: string
  count: number
  share: number // percent of the role's complaints
}

export interface RoleProfile {
  age_group: Share[]
  sex: Share[]
  race: Share[]
}

export interface Demographics {
  start_year: number
  end_year: number
  crime_type: string | null
  borough: string | null
  complaints: number
  victim: RoleProfile
  suspect: RoleProfile
}

export interface ShootingYear {
  year: number
  incidents: number
  victims: number | null
  murders: number | null
}

export interface ShootingArea {
  nta_code: string
  name: string
  borough: string | null
  population: number | null
  incidents: number
  per_100k: number | null
}

export interface ShootingPoint {
  lat: number
  lon: number
  date: string
  murders: number | null
}

export interface Shootings {
  start_year: number
  end_year: number
  borough: string | null
  data_through: string | null
  incidents: number
  by_year: ShootingYear[]
  by_hour: number[]
  top_areas: ShootingArea[]
  points_year: number
  points: ShootingPoint[]
}

export interface SubwayYear {
  year: number
  months: number
  ridership: number
  complaints: number
  per_million_riders: number | null
}

export interface SubwayStation {
  station_complex_id: string
  name: string
  borough: string | null
  lat: number
  lon: number
  ridership: number
  complaints: number
  felonies: number
  per_million_riders: number | null
}

export interface Subway {
  year: number
  years: number[]
  min_ridership: number
  by_year: SubwayYear[]
  stations: SubwayStation[]
}

export interface PlaceCandidate {
  label: string
  lat: number
  lon: number
  borough: string | null
}

export interface AreaRef {
  id: string
  name: string
  population: number | null
}

export interface PlaceProfile {
  lat: number
  lon: number
  borough: string | null
  neighborhood: AreaRef | null
  precinct: AreaRef | null
  council_district: AreaRef | null
  window_start: string
  data_through: string
  rates: { scope: string; complaints: number; population: number | null; per_100k: number | null }[]
  top_types: {
    crime_type: string
    complaints: number
    previous: number
    change_pct: number | null
  }[]
  monthly: { month: string; complaints: number }[]
  forecast: { date: string; predicted: number }[]
  shootings_12m: number | null
  nearest_station: {
    name: string
    distance_m: number
    year: number
    complaints: number
    per_million_riders: number | null
  } | null
}

export type AlertScope = 'reported' | 'all'

export interface Alert {
  precinct: number
  precinct_name: string
  borough: string | null
  crime_type: string
  observed: number
  expected: number
  ratio: number | null
  p_value: number
  history: number[]
}

export interface Alerts {
  window_start: string
  window_end: string
  baseline_years: number
  scope: AlertScope
  tested: number
  skipped_precincts: number[]
  alerts: Alert[]
}

export interface QualityCheck {
  name: string
  label: string
  status: 'pass' | 'warn' | 'fail'
  value: number | null
  detail: string
}

export interface QualityReport {
  run_at: string | null
  checks: QualityCheck[]
}

export type EvaluationModel = 'seasonal_naive' | 'poisson_glm' | 'lightgbm'
export type EvaluationHorizon = 'all' | '1-7' | '8-28' | '29+'

export interface EvaluationRow {
  model: EvaluationModel
  series_scope: 'all' | 'total'
  horizon: EvaluationHorizon
  n: number
  mae: number
  wape: number | null
  coverage: number | null
}

export interface AreaEvaluation {
  area_type: 'precinct' | 'council_district' | 'neighborhood'
  process_date: string
  holdout_start: string
  holdout_end: string
  evaluated_at: string | null
  rows: EvaluationRow[]
}

export interface EvaluationReport {
  areas: AreaEvaluation[]
}

export interface CompstatRow {
  category: string
  is_major: boolean
  week: number | null
  week_prev: number | null
  d28: number | null
  d28_prev: number | null
  ytd: number | null
  ytd_prev: number | null
  chg_2yr: number | null
}

export interface Compstat {
  report: {
    area_type: 'city' | 'precinct'
    area_id: string
    area_name: string
    week_start: string
    week_end: string
    year: number
    rows: CompstatRow[]
    source_url: string
  } | null
}

export const endpoints = {
  map: (granularity: Granularity, date: string | null) =>
    buildUrl(`/api/map/${granularity}`, { date }),
  trend: (granularity: Granularity, days: number, geographyId: string | null) =>
    buildUrl(`/api/trend/${granularity}`, { days, geography_id: geographyId }),
  studio: (
    areaType: string,
    params: {
      area_id?: string
      crime_type?: string
      crime_type_kind?: string
      date?: string | null
    },
  ) => buildUrl(`/api/studio/${areaType}`, params),
  analytics: (params: { start_year: number; end_year: number; crime_type?: string | null }) =>
    buildUrl('/api/analytics', params),
  demographics: (params: {
    start_year: number
    end_year: number
    crime_type?: string | null
    borough?: string | null
  }) => buildUrl('/api/analytics/demographics', params),
  shootings: (params: {
    start_year: number
    end_year: number
    borough?: string | null
    points_year?: number | null
  }) => buildUrl('/api/shootings', params),
  subway: (params: { year?: number | null; borough?: string | null }) =>
    buildUrl('/api/subway', params),
  placeSearch: (q: string) => buildUrl('/api/place/search', { q }),
  placeProfile: (lat: number, lon: number) => buildUrl('/api/place/profile', { lat, lon }),
  alerts: (scope: AlertScope) => buildUrl('/api/alerts', { scope }),
  quality: () => buildUrl('/api/quality'),
  modelEvaluation: () => buildUrl('/api/model-evaluation'),
  compstat: (precinct: number | null) => buildUrl('/api/compstat', { precinct }),
  summary: () => buildUrl('/api/stats/summary'),
  // Served by the chat service, not the data API (same origin, see frontend/nginx.conf).
  assistantHealth: () => '/rag-api/health',
}
