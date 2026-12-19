import type { ReactNode } from 'react'
import { useScrollRegion } from './useScrollRegion'

// A div that scrolls locally instead of widening the page; see useScrollRegion. `label` says
// what it holds ("Accuracy by model"), and is announced when the region takes focus.
export function ScrollRegion({
  label,
  className,
  children,
}: {
  label: string
  className: string
  children: ReactNode
}) {
  const props = useScrollRegion<HTMLDivElement>(label)
  return (
    <div className={className} {...props}>
      {children}
    </div>
  )
}
