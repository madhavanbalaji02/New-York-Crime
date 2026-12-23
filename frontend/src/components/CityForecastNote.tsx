import { Link } from 'react-router'
import { CITY_HOLIDAY_NOTE, CITY_METHOD_NOTE, CITY_NOTE, inHolidayPeriod } from '../cityForecast'

// Beside every citywide forecast: what the figures are, why there is no range, and, only when
// the days shown fall in it, how forecasts for the holiday period have done.
export function CityForecastNote({ days }: { days: { date: string }[] }) {
  return (
    <div className="city-forecast-note">
      <p>
        <strong>Experimental expected baseline.</strong> {CITY_NOTE}
      </p>
      <p>
        {CITY_METHOD_NOTE} {inHolidayPeriod(days) && `${CITY_HOLIDAY_NOTE} `}
        <Link to="/case-study#horizon-evaluation">How this was tested</Link>
      </p>
    </div>
  )
}
