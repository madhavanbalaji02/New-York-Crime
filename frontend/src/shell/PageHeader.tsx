import type { ReactNode } from 'react'

// Every page opens the same way: a small accent label, a tight headline that ends in a period,
// and one short paragraph (the children). `compact` is the internal-page size, so the heading
// never takes the whole first screen; the overview uses the large hero size.
export function PageHeader({
  eyebrow,
  title,
  compact = true,
  children,
}: {
  eyebrow: string
  title: string
  compact?: boolean
  children?: ReactNode
}) {
  return (
    <header className={`page-header${compact ? '' : ' page-header-hero'}`}>
      <p className="eyebrow">{eyebrow}</p>
      <h1>
        <span>{title}</span>
      </h1>
      {children}
    </header>
  )
}
