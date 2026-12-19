import { Component, type ReactNode } from 'react'
import { routeFor } from '../seo/routes.mjs'
import { chunkRecovery, isChunkLoadError, STALE_MESSAGE } from './chunkRecovery'
import { PageHeader } from './PageHeader'

// A route whose code fails to download (offline, or a deploy replaced the bundle) gets a
// clear message and a retry, with the route's own heading, instead of a blank page.
// Errors thrown while rendering the page itself land here too. When the code belongs to an
// older build (chunkRecovery.ts), the message says the site was updated.
// The error itself (a file URL, a stack) is never shown.
export class ChunkBoundary extends Component<
  { path: string; children: ReactNode },
  { failed: boolean; stale: boolean }
> {
  state = { failed: false, stale: false }

  static getDerivedStateFromError(error: unknown) {
    return { failed: true, stale: chunkRecovery.isStale() || isChunkLoadError(error) }
  }

  render() {
    if (!this.state.failed) return this.props.children
    const route = routeFor(this.props.path)
    return (
      <main className="page" id="main">
        {route && (
          <PageHeader eyebrow={route.eyebrow} title={route.h1} compact>
            <p>{route.intro}</p>
          </PageHeader>
        )}
        <section className="card notice-card" role="alert">
          <h2>{this.state.stale ? 'This page was updated' : 'This page didn’t load'}</h2>
          <p>
            {this.state.stale
              ? STALE_MESSAGE
              : 'Part of the site couldn’t be downloaded. Check your connection and try again; if the site was just updated, reloading fetches the new version.'}
          </p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => window.location.reload()}
          >
            Reload the page
          </button>
        </section>
      </main>
    )
  }
}
