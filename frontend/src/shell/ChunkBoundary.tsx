import { Component, type ReactNode } from 'react'
import { routeFor } from '../seo/routes.mjs'
import { PageHeader } from './PageHeader'

// A route whose code fails to download (offline, or a deploy replaced the bundle) gets a
// clear message and a retry, with the route's own heading, instead of a blank page.
// Errors thrown while rendering the page itself land here too.
export class ChunkBoundary extends Component<
  { path: string; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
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
          <h2>This page didn’t load</h2>
          <p>
            Part of the site couldn’t be downloaded. Check your connection and try again; if the
            site was just updated, reloading fetches the new version.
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
