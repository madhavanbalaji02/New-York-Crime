// API dates are plain calendar dates ("2026-09-15"); formatting them in UTC
// keeps the browser's own timezone from shifting them by a day.
const toDate = (iso: string) => new Date(`${iso.slice(0, 10)}T00:00:00Z`)

const weekdayFmt = new Intl.DateTimeFormat('en-US', {
  weekday: 'short',
  timeZone: 'UTC',
})
const shortFmt = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  day: 'numeric',
  timeZone: 'UTC',
})
const longFmt = new Intl.DateTimeFormat('en-US', {
  weekday: 'short',
  month: 'short',
  day: 'numeric',
  year: 'numeric',
  timeZone: 'UTC',
})
const fullFmt = new Intl.DateTimeFormat('en-US', {
  month: 'long',
  day: 'numeric',
  year: 'numeric',
  timeZone: 'UTC',
})
const monthYearFmt = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  year: 'numeric',
  timeZone: 'UTC',
})

export const formatWeekday = (iso: string) => weekdayFmt.format(toDate(iso))
export const formatShortDate = (iso: string) => shortFmt.format(toDate(iso))
export const formatLongDate = (iso: string) => longFmt.format(toDate(iso))
export const formatFullDate = (iso: string) => fullFmt.format(toDate(iso))
export const formatMonthYear = (iso: string) => monthYearFmt.format(toDate(iso))

export const formatCount = (n: number) => Math.round(n).toLocaleString('en-US')

// "12.3K" / "1.1M" — for axis ticks, where full thousands separators crowd.
const compactFmt = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
})
export const formatCompactCount = (n: number) => compactFmt.format(n)
export const formatPredicted = (n: number) => n.toFixed(1)
// Rates span 0.4 (a quiet area's daily forecast) to 20,000+ (yearly, Midtown).
export const formatRate = (n: number) =>
  n >= 100 ? formatCount(n) : n.toLocaleString('en-US', { maximumFractionDigits: 1 })

export function addDays(iso: string, days: number): string {
  const d = toDate(iso)
  d.setUTCDate(d.getUTCDate() + days)
  return d.toISOString().slice(0, 10)
}

export function titleCase(text: string): string {
  return text.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase())
}

// Broad rollup names arrive as "property_count"/"violent_count" — show them
// as "Property"/"Violent".
export function broadCrimeLabel(raw: string): string {
  return titleCase(raw.replace(/_count$/, '').replace(/_/g, ' '))
}

// Indexed by Postgres's EXTRACT(DOW) numbering, which the analytics API passes
// through as-is: 0=Sunday .. 6=Saturday.
export const DAY_LABELS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']

// 0-23 -> "12 AM" / "1 PM". Hours come from the API as plain integers.
export function formatHour(hour: number): string {
  const period = hour < 12 ? 'AM' : 'PM'
  const h12 = hour % 12 === 0 ? 12 : hour % 12
  return `${h12} ${period}`
}
