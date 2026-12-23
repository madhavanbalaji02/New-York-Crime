import type { ReactNode } from 'react'
import type { CountChange } from '../countChange'
import {
  SMALL_BASE_LABEL,
  SMALL_COUNT_NOTE,
  describeCountChange,
  formatDifference,
  formatPercentChange,
} from '../countChange'
import { formatCount } from '../format'

// Screen readers get one sentence, because "1 → 5" is not read as a change.
function Spoken({
  change,
  earlier,
  children,
}: {
  change: CountChange
  earlier?: string
  children: ReactNode
}) {
  return (
    <>
      <span className="visually-hidden">{describeCountChange(change, earlier)}</span>
      <span className="count-change" aria-hidden="true">
        {children}
      </span>
    </>
  )
}

const counts = (change: { previous: number; current: number }) =>
  `${formatCount(change.previous)} → ${formatCount(change.current)}`

/** Under a summary card's figure. `noun` names what is counted: "complaints". */
export function CardChange({
  change,
  noun,
  earlier,
}: {
  change: CountChange
  noun: string
  earlier?: string
}) {
  if (change.basis === 'missing') return <span className="delta">no comparison</span>
  if (change.basis === 'normal') {
    const percent = formatPercentChange(change.percent)
    if (!percent) return <span className="delta">no change</span>
    const up = change.percent > 0
    return (
      <span className={`delta ${up ? 'delta-up' : 'delta-down'}`}>
        <span aria-hidden="true">{up ? '▲ ' : '▼ '}</span>
        {up ? 'up' : 'down'} {percent.slice(1)}
      </span>
    )
  }
  const difference = formatDifference(change.difference)
  return (
    <Spoken change={change} earlier={earlier}>
      <span className="count-change-counts">
        {counts(change)} {noun}
      </span>
      <span className="delta">
        {change.difference === 0 ? difference : `${difference} ${noun}`}
      </span>
      {change.difference !== 0 && (
        <span className="count-change-note">
          {change.basis === 'small-count'
            ? SMALL_COUNT_NOTE
            : `${formatPercentChange(change.percent)}, ${SMALL_BASE_LABEL}`}
        </span>
      )}
    </Spoken>
  )
}

/** In a table cell: the change below the current count, or both counts when they are small.
 *  `showCurrent` is off where another column already shows the current count. */
export function CellChange({
  change,
  current,
  earlier,
  showCurrent = true,
}: {
  change: CountChange
  current: number | null
  earlier?: string
  showCurrent?: boolean
}) {
  if (change.basis === 'missing') {
    return (
      <>
        {showCurrent && (
          <span className="compstat-value">{current === null ? '—' : formatCount(current)}</span>
        )}
        <span className="compstat-change">no comparison</span>
      </>
    )
  }
  const small = change.basis !== 'normal'
  const percent = change.basis === 'small-count' ? null : formatPercentChange(change.percent)
  const main = small ? formatDifference(change.difference) : (percent ?? 'no change')
  const up = change.difference > 0
  return (
    <Spoken change={change} earlier={earlier}>
      {(showCurrent || small) && (
        <span className="compstat-value">
          {small ? counts(change) : formatCount(change.current)}
        </span>
      )}
      <span className="compstat-change">
        {main !== 'no change' && (
          // Red and green only where a percentage stands on its own
          <span className={small ? undefined : up ? 'delta-up' : 'delta-down'}>
            {up ? '▲ ' : '▼ '}
          </span>
        )}
        {main}
      </span>
      {change.basis === 'small-base' && percent && (
        <span className="count-change-note">{percent}, small base</span>
      )}
    </Spoken>
  )
}
