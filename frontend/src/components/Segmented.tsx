import type { ReactNode } from 'react'
import useGlassLens from '../shell/useGlassLens'

// A segmented control whose selection is the same Liquid Glass lens as the top bar: tap an
// option and the glass slides across, or drag it from option to option. `tabs` gives it tab
// semantics (role="tablist", aria-selected) instead of a group of toggle buttons.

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
  const classes = ['segmented', 'glass-bar', small && 'segmented-small', className]
    .filter(Boolean)
    .join(' ')

  return (
    <div
      className={classes}
      role={tabs ? 'tablist' : 'group'}
      aria-label={label}
      {...lens.barProps}
    >
      {options.map((o) => (
        <button
          key={o.value}
          ref={lens.itemRef(o.value)}
          type="button"
          role={tabs ? 'tab' : undefined}
          aria-selected={tabs ? o.value === value : undefined}
          aria-pressed={tabs ? undefined : o.value === value}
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
