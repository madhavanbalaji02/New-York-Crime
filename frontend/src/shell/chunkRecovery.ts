// Recovery when a deploy has replaced the code this tab was loaded with.
//
// Each build names its files by content hash, and a deploy removes the old ones. A tab opened
// before a deploy still runs the old entry script. When it later loads part of the app lazily
// (a page, the map, the chart library), it asks for an old file name that no longer exists,
// and Vite's loader dispatches `vite:preloadError`. Reloading fetches the new index.html
// (served no-cache) and with it the new file names.
//
// - The listener is installed before the app renders (main.tsx imports this first). It calls
//   preventDefault(), so the raw error does not reach the page.
// - At most one automatic reload per build. The entry script's URL, whose hash names the
//   build, is stored in sessionStorage before reloading. It is not cleared when the page
//   loads, so if the files are still missing after the reload, the page cannot loop. A newer
//   build gets one attempt of its own. Without sessionStorage there is no guard, so no
//   automatic reload.
// - No automatic reload while something unsaved is on screen (a chat answer still streaming):
//   holdReload() covers that time.
// - Otherwise, and after the one reload, the part that failed shows STALE_MESSAGE with a
//   Reload button (StaleBuildNotice). The file URL and the browser's error are never shown.

export const STALE_MESSAGE = 'The site was updated. Reload to display this content.'
export const RELOAD_KEY = 'nyc-crime.reloaded-for-build'

type GuardStorage = Pick<Storage, 'getItem' | 'setItem'>

export interface RecoveryEnv {
  buildId: string
  storage: () => GuardStorage | null
  reload: () => void
}

export function createChunkRecovery(env: RecoveryEnv) {
  let stale = false
  let holds = 0
  const listeners = new Set<() => void>()

  // One reload per build: false if this build already had its reload, or it can't be recorded.
  const reloadOnce = (): boolean => {
    let storage: GuardStorage | null
    try {
      storage = env.storage()
      if (!storage || storage.getItem(RELOAD_KEY) === env.buildId) return false
      storage.setItem(RELOAD_KEY, env.buildId)
    } catch {
      return false
    }
    env.reload()
    return true
  }

  return {
    /** The `vite:preloadError` handler. Returns whether it started a reload. */
    onPreloadError(event: Event): boolean {
      event.preventDefault()
      if (!stale) {
        stale = true
        for (const notify of listeners) notify()
      }
      return holds === 0 && reloadOnce()
    },
    /** Hold off automatic reloads (unsaved work on screen); call the result to release. */
    holdReload(): () => void {
      holds++
      let released = false
      return () => {
        if (!released) {
          released = true
          holds--
        }
      }
    },
    /** Whether a lazily loaded file of this build has failed to load. */
    isStale: () => stale,
    subscribe(notify: () => void): () => void {
      listeners.add(notify)
      return () => listeners.delete(notify)
    },
  }
}

export type ChunkRecovery = ReturnType<typeof createChunkRecovery>

// The browser's own wording when a dynamic import's file is missing or isn't JavaScript
// (Chrome, Safari, Firefox), and Vite's when a chunk's CSS is missing.
const CHUNK_ERROR =
  /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|Unable to preload CSS|Expected a JavaScript.* module script/i

export function isChunkLoadError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  return CHUNK_ERROR.test(message)
}

// The entry script's own URL: its content hash changes with every build.
const BUILD_ID = (() => {
  try {
    return new URL(import.meta.url).pathname
  } catch {
    return String(import.meta.url)
  }
})()

export const chunkRecovery = createChunkRecovery({
  buildId: BUILD_ID,
  storage: () => (typeof sessionStorage === 'undefined' ? null : sessionStorage),
  reload: () => window.location.reload(),
})

let installed = false
export function installChunkRecovery(): void {
  if (installed || typeof window === 'undefined') return
  installed = true
  window.addEventListener('vite:preloadError', (event) => {
    chunkRecovery.onPreloadError(event)
  })
}
