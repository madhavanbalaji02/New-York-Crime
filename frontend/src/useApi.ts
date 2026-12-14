import { useEffect, useState } from 'react'

// Shown while the pipeline hasn't loaded the crime tables yet: the backend answers 503 with
// code "data_not_loaded" (backend/src/nyc_crime_backend/core/errors.py).
export const DATA_NOT_LOADED =
  'The crime data is still loading. This will work once the first pipeline run has finished.'

// The message to show for a failed response: the API's own `detail` when it sent one.
async function errorMessage(res: Response): Promise<string> {
  let body: { code?: string; detail?: unknown } | undefined
  try {
    body = await res.json()
  } catch {
    body = undefined
  }
  if (res.status === 503 && body?.code === 'data_not_loaded') return DATA_NOT_LOADED
  if (typeof body?.detail === 'string') return `${res.status}: ${body.detail}`
  return `${res.status} ${res.statusText}`
}

interface ApiState<T> {
  data?: T
  // The URL `data` came from, so callers can tell stale data from fresh.
  dataUrl?: string
  error?: string
  loading: boolean
}

// Fetches `url` whenever it changes; pass null to skip. Keeps the previous
// data while a new request is in flight so panels dim instead of blanking.
export function useApi<T>(url: string | null): ApiState<T> {
  const [state, setState] = useState<ApiState<T>>({ loading: url !== null })

  useEffect(() => {
    if (url === null) return
    const controller = new AbortController()
    setState((prev) => ({ ...prev, loading: true, error: undefined }))

    fetch(url, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) throw new Error(await errorMessage(res))
        return res.json() as Promise<T>
      })
      .then((data) => setState({ data, dataUrl: url, loading: false }))
      .catch((err: Error) => {
        if (err.name === 'AbortError') return
        // fetch() itself rejects (TypeError) only when the server can't be reached at all.
        const error = err instanceof TypeError ? 'the data service is unreachable' : err.message
        setState((prev) => ({ ...prev, error, loading: false }))
      })

    return () => controller.abort()
  }, [url])

  return state
}
