import { STALE_MESSAGE } from './chunkRecovery'

// Shown in place of a part of the page whose code belongs to an older build (chunkRecovery.ts).
// Only that part is replaced: the rest of the page, such as a chat answer's text and table,
// stays on screen.
export function StaleBuildNotice() {
  return (
    <div className="stale-notice" role="alert">
      <p>{STALE_MESSAGE}</p>
      <button type="button" className="btn btn-primary" onClick={() => window.location.reload()}>
        Reload
      </button>
    </div>
  )
}
