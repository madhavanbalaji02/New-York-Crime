// The Cloudflare Worker: proxies the APIs with security headers, serves static files untouched.
import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import worker from '../worker/index.js'
import { API_HEADERS } from '../worker/security-headers.js'

const realFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = realFetch
})

const ENV = {
  ORIGIN_URL: 'https://origin.example.org',
  ORIGIN_SECRET: 'x'.repeat(40),
  ASSETS: { fetch: async () => new Response('<html></html>', { headers: { 'X-From': 'assets' } }) },
}

test('API responses get the security headers and keep their own', async () => {
  let forwarded
  globalThis.fetch = async (url, init) => {
    forwarded = { url: String(url), headers: init.headers }
    return new Response('{"ok":true}', {
      status: 200,
      headers: { 'Content-Type': 'application/json', 'Retry-After': '9' },
    })
  }
  const res = await worker.fetch(
    new Request('https://nyccrime.fyi/rag-api/health', {
      headers: { 'CF-Connecting-IP': '203.0.113.7' },
    }),
    ENV,
  )
  assert.equal(res.status, 200)
  for (const [k, v] of Object.entries(API_HEADERS)) assert.equal(res.headers.get(k), v, k)
  assert.equal(res.headers.get('Retry-After'), '9')
  assert.equal(forwarded.url, 'https://origin.example.org/rag-api/health')
  assert.equal(forwarded.headers.get('X-Origin-Secret'), ENV.ORIGIN_SECRET)
  assert.equal(forwarded.headers.get('X-Visitor-IP'), '203.0.113.7')
})

test('429 and 503 from the chat service pass through with Retry-After', async () => {
  globalThis.fetch = async () =>
    new Response('{"detail":"busy"}', {
      status: 503,
      headers: { 'Content-Type': 'application/json', 'Retry-After': '30' },
    })
  const res = await worker.fetch(new Request('https://nyccrime.fyi/rag-api/chat', { method: 'POST', body: '{}' }), ENV)
  assert.equal(res.status, 503)
  assert.equal(res.headers.get('Retry-After'), '30')
  assert.equal(res.headers.get('X-Content-Type-Options'), 'nosniff')
})

test("nginx's per-visitor 429 keeps its single Retry-After: 60 and JSON body", async () => {
  const body =
    '{"detail": "You have asked several questions in a short time. Please wait a minute and try again."}'
  globalThis.fetch = async () =>
    new Response(body, {
      status: 429,
      headers: { 'Content-Type': 'application/json', 'Retry-After': '60' },
    })
  const res = await worker.fetch(
    new Request('https://nyccrime.fyi/rag-api/chat', { method: 'POST', body: '{}' }),
    ENV,
  )
  assert.equal(res.status, 429)
  assert.equal(res.headers.get('Retry-After'), '60') // one value: Headers.get joins duplicates
  assert.equal(res.headers.get('Content-Type'), 'application/json')
  assert.equal(await res.text(), body)
  for (const [k, v] of Object.entries(API_HEADERS)) assert.equal(res.headers.get(k), v, k)
})

test('a streamed chat answer gets no Retry-After', async () => {
  globalThis.fetch = async () =>
    new Response('event: done\ndata: {}\n\n', { headers: { 'Content-Type': 'text/event-stream' } })
  const res = await worker.fetch(
    new Request('https://nyccrime.fyi/rag-api/chat', { method: 'POST', body: '{}' }),
    ENV,
  )
  assert.equal(res.status, 200)
  assert.equal(res.headers.get('Retry-After'), null)
})

test('origin offline: JSON 503 with Retry-After and security headers', async () => {
  globalThis.fetch = async () => {
    throw new Error('tunnel down')
  }
  const res = await worker.fetch(new Request('https://nyccrime.fyi/api/health'), ENV)
  assert.equal(res.status, 503)
  assert.equal(res.headers.get('Retry-After'), '300')
  assert.equal(res.headers.get('Content-Security-Policy'), API_HEADERS['Content-Security-Policy'])
})

test('static paths go to the assets binding (headers from public/_headers)', async () => {
  const res = await worker.fetch(new Request('https://nyccrime.fyi/analytics'), ENV)
  assert.equal(res.headers.get('X-From'), 'assets')
})
