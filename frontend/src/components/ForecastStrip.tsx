import { FORECAST_DAYS_SHOWN } from '../forecast'
import type { ForecastDay } from '../forecast'
import { formatCount, formatShortDate, formatWeekday } from '../format'
import { CityForecastNote } from './CityForecastNote'
import { StatusMessage } from './StatusMessage'

// Red ▲ = more crime than the comparison day, green ▼ = less.
function ComparisonDelta({
  forecast,
  comparison,
}: Pick<ForecastDay, 'comparison'> & { forecast: number }) {
  if (!comparison) return null
  const when = `${formatWeekday(comparison.date)}, ${formatShortDate(comparison.date)}`
  const diff = Math.round(forecast) - Math.round(comparison.count)
  if (diff === 0) {
    return (
      <span className="forecast-compare">
        Same as {when} ({formatCount(comparison.count)})
      </span>
    )
  }
  const up = diff > 0
  return (
    <span className="forecast-compare">
      <span className={up ? 'delta-up' : 'delta-down'} aria-hidden="true">
        {up ? '▲' : '▼'}
      </span>{' '}
      {formatCount(Math.abs(diff))} {up ? 'more' : 'fewer'} than {when} (
      {formatCount(comparison.count)})
    </span>
  )
}

interface Props {
  days: ForecastDay[]
  ready: boolean
  loading: boolean
  error?: string
  scopeLabel: string
  // The whole city: point forecasts only, with the note that says so.
  citywide: boolean
  selectedDate: string | null
  onSelect: (date: string) => void
}

// Fed by the `predicted` part of GET /api/trend/{granularity}.
export function ForecastStrip({
  days,
  ready,
  loading,
  error,
  scopeLabel,
  citywide,
  selectedDate,
  onSelect,
}: Props) {
  return (
    <section className={`card forecast${loading ? ' is-loading' : ''}`}>
      <div className="card-head">
        <h2>Next {FORECAST_DAYS_SHOWN} days</h2>
        <p className="card-sub">
          Forecast of reported complaint counts per day for {scopeLabel}, each compared with the
          latest real day on the same weekday.{' '}
          {days.some((d) => d.low !== null) &&
            '“Likely” is a daily range that targets 80% coverage. '}
          Pick a day to show it on the map.
        </p>
      </div>
      {!ready ? (
        <StatusMessage error={error} what="the forecast" />
      ) : days.length === 0 ? (
        <p className="status">
          No forecast yet. predict_daily_dag writes one after each night’s data load.
        </p>
      ) : (
        <div className="forecast-days">
          {days.map((day) => (
            <button
              key={day.date}
              type="button"
              className="forecast-day"
              aria-pressed={day.date === selectedDate}
              onClick={() => onSelect(day.date)}
            >
              <span className="forecast-weekday">{formatWeekday(day.date)}</span>
              <span className="forecast-date">{formatShortDate(day.date)}</span>
              <span className="forecast-value">{formatCount(day.count)}</span>
              <span className="forecast-unit">forecast complaints</span>
              {day.low !== null && day.high !== null && (
                <span className="forecast-range">
                  likely {formatCount(day.low)}–{formatCount(day.high)}
                </span>
              )}
              <ComparisonDelta forecast={day.count} comparison={day.comparison} />
            </button>
          ))}
        </div>
      )}
      {ready && citywide && days.length > 0 && <CityForecastNote days={days} />}
    </section>
  )
}
