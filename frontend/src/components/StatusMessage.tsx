import { DATA_NOT_LOADED } from '../useApi'

export function StatusMessage({ error, what }: { error?: string; what: string }) {
  if (error === DATA_NOT_LOADED) {
    return (
      <p className="status status-pending" role="status">
        {DATA_NOT_LOADED}
      </p>
    )
  }
  if (error) {
    return (
      <p className="status status-error" role="alert">
        Couldn’t load {what} ({error}).
      </p>
    )
  }
  // A placeholder about the size of a chart, so the card doesn't grow (and push the page down)
  // when the data arrives. The text is for screen readers; the block is what people see.
  return (
    <div className="status-loading">
      <p className="visually-hidden" role="status">
        Loading {what}…
      </p>
      <div className="skeleton skeleton-chart" aria-hidden="true" />
    </div>
  )
}
