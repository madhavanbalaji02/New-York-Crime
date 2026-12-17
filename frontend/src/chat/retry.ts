// Retry-After from the chat endpoint: nginx's per-visitor limit (429, 60 s), the service's busy
// conversation (429) and capacity or restart (503) responses all carry it. Plain functions with
// erasable types only, so `npm test` imports this file directly.

/** Seconds the server asked the client to wait, or null when absent or not a positive number. */
export function parseRetryAfter(value: string | null): number | null {
  if (value === null || value.trim() === '') return null
  const seconds = Number(value)
  return Number.isFinite(seconds) && seconds > 0 ? Math.ceil(seconds) : null
}

/** The server's own explanation, with the wait when it gave one. */
export function busyMessage(detail: string, retryAfter: number | null): string {
  return retryAfter ? `${detail} (try again in about ${retryAfter} seconds)` : detail
}
