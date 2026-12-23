// How far past the last real data the shown days are: "85 to 91 days past the data cutoff".
export function horizonText(lastActual: string, days: { date: string }[]): string {
  const after = (date: string) =>
    Math.round((Date.parse(date) - Date.parse(lastActual)) / 86_400_000)
  const [first, last] = [after(days[0].date), after(days[days.length - 1].date)]
  return `${first === last ? first : `${first} to ${last}`} days past the data cutoff`
}
