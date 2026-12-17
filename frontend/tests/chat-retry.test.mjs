// The chat client shows how long to wait when the server says so (Retry-After on 429 and 503).
// Imports the real TypeScript sources (erasable syntax only; Node strips the types).
import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import { busyMessage, parseRetryAfter } from '../src/chat/retry.ts'
import { ChatHttpError, streamChat } from '../src/chat/stream.ts'

const realFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = realFetch
})

const LIMITED =
  'You have asked several questions in a short time. Please wait a minute and try again.'

async function failWith(status, headers, body) {
  globalThis.fetch = async () => new Response(JSON.stringify(body), { status, headers })
  try {
    await streamChat({ message: 'q', thread_id: 'thread-abcdefgh' }, () => {})
  } catch (e) {
    return e
  }
  assert.fail('streamChat should have thrown')
}

test('Retry-After is read as whole seconds, and ignored when absent or invalid', () => {
  assert.equal(parseRetryAfter('60'), 60)
  assert.equal(parseRetryAfter('12.2'), 13)
  for (const v of [null, '', '0', '-5', 'soon', 'Wed, 21 Oct 2026 07:28:00 GMT']) {
    assert.equal(parseRetryAfter(v), null, String(v))
  }
})

test('the nginx per-visitor 429 shows its JSON message and the 60 second wait', async () => {
  const err = await failWith(
    429,
    { 'Content-Type': 'application/json', 'Retry-After': '60' },
    { detail: LIMITED },
  )
  assert.ok(err instanceof ChatHttpError)
  assert.equal(err.status, 429)
  assert.equal(err.busy, true)
  assert.equal(err.retryAfter, 60)
  assert.equal(busyMessage(err.message, err.retryAfter), `${LIMITED} (try again in about 60 seconds)`)
})

test('a 503 at capacity keeps its own Retry-After', async () => {
  const err = await failWith(
    503,
    { 'Content-Type': 'application/json', 'Retry-After': '30' },
    { detail: 'The assistant is busy right now.', retry_after: 30 },
  )
  assert.equal(err.busy, true)
  assert.equal(err.retryAfter, 30)
})

test('without Retry-After the message has no invented wait', async () => {
  const err = await failWith(429, { 'Content-Type': 'application/json' }, { detail: LIMITED })
  assert.equal(err.retryAfter, null)
  assert.equal(busyMessage(err.message, err.retryAfter), LIMITED)
})
