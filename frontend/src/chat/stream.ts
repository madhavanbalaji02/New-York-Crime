// Client for POST /rag-api/chat (text/event-stream). EventSource only does GET, so this reads
// the response body stream and splits it into `event:` / `data:` blocks itself.

export const RAG_API = '/rag-api'

export class ChatHttpError extends Error {}

export async function streamChat(
  body: { message: string; thread_id: string; user_id?: string },
  onEvent: (event: string, data: unknown) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${RAG_API}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const j = (await res.json()) as { detail?: unknown }
      if (typeof j.detail === 'string') detail = j.detail
    } catch {
      /* not JSON */
    }
    throw new ChatHttpError(detail)
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    let sep: number
    while ((sep = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      let event = 'message'
      const data: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7)
        else if (line.startsWith('data: ')) data.push(line.slice(6))
      }
      if (data.length) {
        try {
          onEvent(event, JSON.parse(data.join('\n')))
        } catch {
          /* ignore a malformed block rather than break the stream */
        }
      }
    }
  }
}

export async function sendFeedback(traceId: string, value: 0 | 1): Promise<void> {
  const res = await fetch(`${RAG_API}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ trace_id: traceId, value }),
  })
  if (!res.ok) throw new Error(`${res.status}`)
}
