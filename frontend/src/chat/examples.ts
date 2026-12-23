// The questions suggested on the overview and in an empty chat.

const MONTH_DAY = new Intl.DateTimeFormat('en-US', {
  month: 'long',
  day: 'numeric',
  timeZone: 'UTC',
})

function dayAfter(iso: string, days: number): Date {
  const d = new Date(`${iso}T00:00:00Z`)
  d.setUTCDate(d.getUTCDate() + days)
  return d
}

// One area, one crime type and exact dates: the next seven days, so the example never asks
// about days that have passed. `today` is New York's date (forecast.ts, nyToday).
export function forecastExample(today: string): string {
  const start = dayAfter(today, 1)
  const end = dayAfter(today, 7)
  const startYear = start.getUTCFullYear()
  const endYear = end.getUTCFullYear()
  const from = MONTH_DAY.format(start) + (startYear === endYear ? '' : `, ${startYear}`)
  return (
    'Forecast robbery complaints for the 75th Precinct ' +
    `from ${from} through ${MONTH_DAY.format(end)}, ${endYear}.`
  )
}

export function suggestedQuestions(today: string): string[] {
  return [
    'How did robbery change in Brooklyn from 2023 to 2024?',
    'Compare Astoria with Queens.',
    forecastExample(today),
    'Which precincts neighboring the 75th saw robbery increase?',
  ]
}
