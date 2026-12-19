import { useEffect, useRef, type KeyboardEvent, type ReactNode } from 'react'
import useGlassLens from '../shell/useGlassLens'

// A segmented control whose selection is the same Liquid Glass lens as the top bar: tap an
// option and the glass slides across, or drag it from option to option. It is a radio group
// for assistive technology and the keyboard: one Tab stop, arrow keys move the choice. `tabs`
// gives it tab semantics (role="tablist", aria-selected) instead.

export type SegmentedOption<T extends string> = { value: T; label: ReactNode }

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
  small = false,
  tabs = false,
  className,
}: {
  options: SegmentedOption<T>[]
  value: T
  onChange: (value: T) => void
  label?: string
  small?: boolean
  tabs?: boolean
  className?: string
}) {
  const lens = useGlassLens({
    keys: options.map((o) => o.value),
    active: value,
    onSelect: (key) => onChange(key as T),
  })
  const buttons = useRef(new Map<string, HTMLButtonElement>())
  // On a narrow phone the options can be wider than the screen and scroll sideways inside the
  // control. Keep the chosen one in view, by scrolling only the control (never the page).
  useEffect(() => {
    const button = buttons.current.get(value)
    const bar = button?.parentElement
    if (!button || !bar || bar.scrollWidth <= bar.clientWidth) return
    const r = button.getBoundingClientRect()
    const b = bar.getBoundingClientRect()
    const left = r.left - b.left - bar.clientLeft + bar.scrollLeft
    const right = left + r.width
    if (left < bar.scrollLeft) bar.scrollLeft = left - 3
    else if (right > bar.scrollLeft + bar.clientWidth) bar.scrollLeft = right - bar.clientWidth + 3
  }, [value])
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]
    const edge = e.key === 'Home' ? 0 : e.key === 'End' ? options.length - 1 : null
    if (step === undefined && edge === null) return
    e.preventDefault()
    const at = options.findIndex((o) => o.value === value)
    const next = options[edge ?? (at + (step as number) + options.length) % options.length]
    onChange(next.value)
    buttons.current.get(next.value)?.focus()
  }
  const classes = ['segmented', 'glass-bar', small && 'segmented-small', className]
    .filter(Boolean)
    .join(' ')

  return (
    <div
      className={classes}
      role={tabs ? 'tablist' : 'radiogroup'}
      aria-label={label}
      {...lens.barProps}
      onKeyDown={onKeyDown}
    >
      {options.map((o) => (
        <button
          key={o.value}
          ref={(el) => {
            lens.itemRef(o.value)(el)
            if (el) buttons.current.set(o.value, el)
            else buttons.current.delete(o.value)
          }}
          type="button"
          role={tabs ? 'tab' : 'radio'}
          aria-selected={tabs ? o.value === value : undefined}
          aria-checked={tabs ? undefined : o.value === value}
          tabIndex={o.value === value ? 0 : -1}
          className={o.value === value ? 'active' : undefined}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
      <span className="glass-lens" ref={lens.lensRef} aria-hidden="true">
        <span className="glass-lens-content" ref={lens.contentRef}>
          {options.map((o) => (
            <span
              key={o.value}
              ref={lens.ghostRef(o.value)}
              className="segmented-ghost glass-ghost"
            >
              {o.label}
            </span>
          ))}
        </span>
      </span>
      {lens.hapticLayer}
    </div>
  )
}
