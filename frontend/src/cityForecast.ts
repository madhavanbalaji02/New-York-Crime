// Citywide daily totals are shown as point forecasts only. In a backtest dated
// December 23, 2026 their range, meant to hold 80% of days, held 68% at the distances then on
// screen and too few at every other distance, so it is withheld here. The API still sends it.
import type { Trend } from './api'

export const CITY_NOTE =
  'Citywide values are experimental point forecasts of reported complaints. A defensible uncertainty range is not currently available for this series.'
export const CITY_METHOD_NOTE =
  'Historical testing found that the previous citywide range did not achieve its intended 80% coverage, so it is not shown.'
export const CITY_HOLIDAY_NOTE =
  'In historical backtests, forecasts for the December 24–30 period tended to run high.'

/** A total for the whole city: the API names no area. */
export function isCitywide(trend: Trend | undefined): boolean {
  return trend !== undefined && trend.geography_id == null
}

/** The trend as the site shows it. Without an area it is a citywide total: no bounds, no
 * coverage figures. An area's trend is returned unchanged. */
export function withoutCityRange(trend: Trend | undefined): Trend | undefined {
  if (!trend || !isCitywide(trend)) return trend
  return {
    ...trend,
    forecast_range: null,
    predicted: trend.predicted.map(({ date, count }) => ({ date, count })),
  }
}

/** Whether any shown day falls in the period the holiday note is about. */
export function inHolidayPeriod(days: { date: string }[]): boolean {
  return days.some(({ date }) => date.slice(5) >= '12-24' && date.slice(5) <= '12-30')
}
