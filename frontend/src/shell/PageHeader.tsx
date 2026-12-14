import type { ReactNode } from 'react'

// Every page opens the same way as madhavanbalaji.com's sections: a small accent label,
// a large tight headline that ends in a period, and one short paragraph (the children).
export function PageHeader({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string
  title: string
  children?: ReactNode
}) {
  return (
    <header className="page-header">
      <p className="eyebrow">{eyebrow}</p>
      <h1>
        <span>{title}</span>
      </h1>
      {children}
    </header>
  )
}
