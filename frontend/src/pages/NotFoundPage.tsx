import { Link } from 'react-router'
import { PageHeader } from '../shell/PageHeader'

// Any unknown path. RouteMeta marks it noindex, so it never enters search results.
export function NotFoundPage() {
  return (
    <main className="page" id="main">
      <PageHeader eyebrow="Page not found" title="This page doesn’t exist." compact>
        <p>The address may be mistyped, or the page may have moved.</p>
      </PageHeader>
      <div className="cta-row">
        <Link className="btn btn-primary" to="/">
          Go to the overview
        </Link>
        <Link className="btn btn-secondary" to="/forecasts">
          See the forecasts
        </Link>
      </div>
    </main>
  )
}
