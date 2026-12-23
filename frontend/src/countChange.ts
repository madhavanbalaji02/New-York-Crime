// How a change between two counts is shown: the one place that decides when a percentage helps.
//
// From 1 to 5 complaints is +400%, which is correct and misleading. So below SMALL_COUNT in the
// earlier period there is no percentage, below SMALL_BASE it is secondary and labelled, and the
// counts come first in both. The thresholds are a presentation choice. They are not a test of
// statistical significance, and a percentage shown above them is not a claim of one.
import { formatCount } from './format'

export const SMALL_COUNT = 20
export const SMALL_BASE = 50
export const SMALL_COUNT_NOTE = 'Small counts: percentage change omitted.'
export const SMALL_BASE_LABEL = 'small comparison base'
export const TABLE_NOTE =
  `With fewer than ${SMALL_COUNT} in the earlier period, the change is shown as a count, not a ` +
  `percentage. From ${SMALL_COUNT} to ${SMALL_BASE - 1}, the percentage is marked “small base”.`

export type CountChange =
  | { basis: 'missing' }
  | { basis: 'small-count'; previous: number; current: number; difference: number }
  | {
      basis: 'small-base' | 'normal'
      previous: number
      current: number
      difference: number
      percent: number
    }

const known = (n: number | null | undefined): n is number => Number.isFinite(n)

/** A missing count is not a zero: without both counts there is no change to show. */
export function countChange(
  previous: number | null | undefined,
  current: number | null | undefined,
): CountChange {
  if (!known(previous) || !known(current)) return { basis: 'missing' }
  const counts = { previous, current, difference: current - previous }
  if (previous < SMALL_COUNT) return { basis: 'small-count', ...counts }
  return {
    basis: previous < SMALL_BASE ? 'small-base' : 'normal',
    ...counts,
    percent: (100 * counts.difference) / previous,
  }
}

const sign = (n: number) => (n > 0 ? '+' : '−')

/** "+4", "−4" or "no change". */
export const formatDifference = (difference: number) =>
  difference === 0 ? 'no change' : `${sign(difference)}${formatCount(Math.abs(difference))}`

/** "+50%", "−4.2%", or null when it would round to zero. */
export function formatPercentChange(percent: number): string | null {
  const size = Math.abs(percent)
  return size < 0.05 ? null : `${sign(percent)}${size.toFixed(size < 10 ? 1 : 0)}%`
}

/** One sentence for screen readers, with the same rules as the visible text. */
export function describeCountChange(change: CountChange, earlier = 'in the earlier period') {
  if (change.basis === 'missing') return 'No comparison available.'
  const { previous, current, difference } = change
  const from = `${formatCount(previous)} ${earlier}`
  const base =
    difference === 0
      ? `${formatCount(current)}, no change from ${from}.`
      : `${formatCount(current)}, ${difference > 0 ? 'up' : 'down'} ` +
        `${formatCount(Math.abs(difference))} from ${from}.`
  if (difference === 0) return base
  if (change.basis === 'small-count') return `${base} ${SMALL_COUNT_NOTE}`
  const percent = formatPercentChange(change.percent)
  if (!percent) return base
  return change.basis === 'small-base'
    ? `${base} ${percent}, ${SMALL_BASE_LABEL}.`
    : `${base} ${percent}.`
}
