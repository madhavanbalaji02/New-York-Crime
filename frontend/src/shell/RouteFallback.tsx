import { routeFor } from '../seo/routes.mjs'
import { PageHeader } from './PageHeader'

// What a lazy route shows while its code downloads: its real heading and introduction (from
// src/seo/routes.mjs, the same text the page renders) and grey blocks the size of what is
// coming, so nothing jumps when it arrives and the page is never just "Loading…".
export function RouteFallback({ path }: { path: string }) {
  const route = routeFor(path)
  return (
    <main className="page" id="main" aria-busy="true">
      {route && (
        <PageHeader eyebrow={route.eyebrow} title={route.h1} compact={path !== '/'}>
          <p>{route.intro}</p>
        </PageHeader>
      )}
      <p className="visually-hidden" role="status">
        Loading {route?.crumb ?? 'the page'}…
      </p>
      <div className="skeleton-row" aria-hidden="true">
        <span className="skeleton skeleton-control" />
        <span className="skeleton skeleton-control" />
      </div>
      <div className="skeleton skeleton-card skeleton-tall" aria-hidden="true" />
      <div className="skeleton skeleton-card" aria-hidden="true" />
    </main>
  )
}
