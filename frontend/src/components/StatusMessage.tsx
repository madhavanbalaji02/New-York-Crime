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
  return <p className="status">Loading {what}…</p>
}
