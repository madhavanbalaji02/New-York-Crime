// The Cloudflare Worker: proxies the APIs with security headers, serves static files untouched.
import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import worker from '../worker/index.js'
import { API_HEADERS } from '../worker/security-headers.js'

const realFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = realFetch
})

let assetRequests = []
const ENV = {
  ORIGIN_URL: 'https://origin.example.org',
  ORIGIN_SECRET: 'x'.repeat(40),
  ASSETS: {
    fetch: async (request) => {
      assetRequests.push(new URL(request.url).pathname)
      return new Response('<html></html>', {
        headers: { 'X-From': 'assets', 'Content-Type': 'text/html; charset=utf-8' },
      })
    },
  },
}
afterEach(() => {
  assetRequests = []
})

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

// The Worker runs for a static path only when no file matches (not_found_handling "none").
test('a missing hashed /assets/ file is a 404 that is never cached and never the app', async () => {
  for (const name of ['vega-interpreter-BLkMPUUV.js', 'index-OLD12345.css', 'nested/x.js']) {
    const res = await worker.fetch(new Request(`https://nyccrime.fyi/assets/${name}`), ENV)
    assert.equal(res.status, 404, name)
    assert.equal(res.headers.get('Cache-Control'), 'no-store', name)
    assert.match(res.headers.get('Content-Type'), /^text\/plain/, name)
    assert.doesNotMatch(res.headers.get('Content-Type'), /javascript|html/, name)
    assert.equal(res.headers.get('X-Content-Type-Options'), 'nosniff', name)
    assert.doesNotMatch(await res.text(), /<html|<div id="root"/, name)
  }
  assert.deepEqual(assetRequests, [], 'the app is never fetched for a missing asset')
})

test('any other path with no file gets the app (index.html) for its router', async () => {
  for (const path of ['/no-such-page', '/area/precinct/75', '/assetsx/a.js']) {
    const res = await worker.fetch(new Request(`https://nyccrime.fyi${path}`), ENV)
    assert.equal(res.status, 200, path)
    assert.equal(res.headers.get('X-From'), 'assets', path)
  }
  assert.deepEqual(assetRequests, ['/', '/', '/'])
})

test('wrangler.jsonc: files are served directly; misses reach the Worker', async () => {
  const { readFileSync } = await import('node:fs')
  const raw = readFileSync(new URL('../wrangler.jsonc', import.meta.url), 'utf8')
  const config = JSON.parse(raw.replace(/^\s*\/\/.*$/gm, ''))
  assert.equal(config.assets.not_found_handling, 'none')
  // The Worker must not run first for files that exist (they would all become Worker requests).
  assert.deepEqual(config.assets.run_worker_first, ['/api/*', '/rag-api/*'])
})
