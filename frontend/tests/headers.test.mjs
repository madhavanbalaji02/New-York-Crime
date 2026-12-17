// The security headers are the same everywhere the site is served, and strict enough.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { API_HEADERS, CSP, PAGE_HEADERS } from '../worker/security-headers.js'

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), 'utf8')
const REQUIRED = [
  'Strict-Transport-Security',
  'X-Content-Type-Options',
  'Referrer-Policy',
  'Content-Security-Policy',
  'Permissions-Policy',
]

test('page and API headers include every required header', () => {
  for (const h of REQUIRED) {
    assert.ok(PAGE_HEADERS[h], `page: ${h}`)
    assert.ok(API_HEADERS[h], `api: ${h}`)
  }
  assert.equal(PAGE_HEADERS['X-Content-Type-Options'], 'nosniff')
  assert.match(PAGE_HEADERS['Strict-Transport-Security'], /max-age=\d{7,}/)
})

test('CSP: no eval, no inline script, no framing', () => {
  const directives = Object.fromEntries(
    CSP.split(';').map((d) => {
      const [name, ...values] = d.trim().split(/\s+/)
      return [name, values]
    }),
  )
  assert.ok(!CSP.includes('unsafe-eval'))
  assert.deepEqual(directives['script-src'], ["'self'"])
  assert.deepEqual(directives['frame-ancestors'], ["'none'"])
  assert.deepEqual(directives['object-src'], ["'none'"])
  assert.match(API_HEADERS['Content-Security-Policy'], /default-src 'none'/)
  assert.match(API_HEADERS['Content-Security-Policy'], /frame-ancestors 'none'/)
})

test('public/_headers applies exactly PAGE_HEADERS to every static path', () => {
  const text = read('public/_headers')
  const block = text.split(/\n(?=\/)/).find((b) => b.startsWith('/*'))
  const got = Object.fromEntries(
    block
      .split('\n')
      .slice(1)
      .filter((l) => l.trim())
      .map((l) => [l.trim().slice(0, l.trim().indexOf(':')), l.trim().slice(l.trim().indexOf(':') + 1).trim()]),
  )
  assert.deepEqual(got, PAGE_HEADERS)
})

test('the self-hosted nginx origin sends the same headers', () => {
  const conf = read('nginx-security-headers.conf')
  for (const [k, v] of Object.entries(PAGE_HEADERS)) {
    assert.ok(conf.includes(`add_header ${k} "${v}" always;`), k)
  }
  const site = read('nginx-site.conf')
  // Locations with their own add_header must re-include the headers (nginx drops inherited ones).
  for (const loc of ['location /assets/', 'location = /index.html']) {
    const body = site.slice(site.indexOf(loc), site.indexOf('}', site.indexOf(loc)))
    assert.match(body, /include \/etc\/nginx\/nyc-security-headers\.conf;/, loc)
  }
})

test('index.html has no inline script (the theme bootstrap is external)', () => {
  const html = read('index.html')
  for (const m of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
    assert.match(m[1], /\bsrc=/, 'inline <script> in index.html')
    assert.equal(m[2].trim(), '')
  }
  assert.match(html, /<script src="\/theme-init\.js"><\/script>/)
  assert.match(read('public/theme-init.js'), /localStorage\.getItem\('theme'\)/)
})

test('global chat capacity limits exist in nginx besides the per-visitor one', () => {
  const conf = read('nginx.conf')
  const site = read('nginx-site.conf')
  assert.match(conf, /limit_req_zone \$binary_remote_addr zone=chat:/)
  assert.match(conf, /limit_req_zone \$chat_all zone=chat_global:/)
  assert.match(conf, /limit_conn_zone \$chat_all zone=chat_streams:/)
  assert.match(site, /limit_req zone=chat_global/)
  assert.match(site, /limit_conn chat_streams \d+;/)
  assert.match(site, /add_header Retry-After/)
})
