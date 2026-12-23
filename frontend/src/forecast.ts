import type { Trend } from './api'
import { addDays } from './format'

// Matches the backend's forecast_days_ahead default (core/config.py). The
// pipeline actually writes one extra buffer day past this so a full week is
// still available right up until the next nightly run — see
// predict_daily.py's STALENESS_BUFFER_DAYS. Capping here to this fixed count
// keeps the card count and heading stable across the day instead of
// fluctuating between 7 and 8 depending on how stale the last run is.
export const FORECAST_DAYS_SHOWN = 7

export interface ForecastDay {
  date: string
  count: number
  // Likely range (80% target), when the pipeline has measured one.
  low: number | null
  high: number | null
  // The latest real day on the same weekday, for comparison. NYPD data is
  // published quarterly, so "the same day last week" has no data yet.
  comparison: { date: string; count: number } | null
}

// Today's date in New York as YYYY-MM-DD — the same "today" the backend's
// predict_daily.py forecasts from.
export function nyToday(): string {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(new Date())
}

function latestSameWeekday(date: string, lastActual: string, actualByDate: Map<string, number>) {
  let day = addDays(date, -7)
  while (day > lastActual) day = addDays(day, -7)
  const count = actualByDate.get(day)
  return count === undefined ? null : { date: day, count }
}

// The forecast is every prediction dated after today. How many days that
// covers is set by forecast_days_ahead in the backend config.
export function forecastDays(trend: Trend | undefined, today: string): ForecastDay[] {
  const lastActual = trend?.last_actual_date
  if (!trend || !lastActual) return []
  const actualByDate = new Map(trend.actual.map((p) => [p.date, p.count]))
  return trend.predicted
    .filter((p) => p.date > today)
    .slice(0, FORECAST_DAYS_SHOWN)
    .map((p) => ({
      date: p.date,
      count: p.count,
      low: p.low ?? null,
      high: p.high ?? null,
      comparison: latestSameWeekday(p.date, lastActual, actualByDate),
    }))
}
