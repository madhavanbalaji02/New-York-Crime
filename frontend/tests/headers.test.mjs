// The security headers are the same everywhere the site is served, and strict enough.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { API_HEADERS, CSP, HSTS, PAGE_HEADERS } from '../worker/security-headers.js'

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
})

// The first release stages HSTS at one day (deploy/RUNBOOK.md, "HSTS rollout"). Raising it is
// a deliberate change to this constant, which every surface below must then follow.
const STAGES = [86400, 604800, 31536000]

test('HSTS: one staged value, identical in the Worker, static headers and nginx', () => {
  const m = HSTS.match(/^max-age=(\d+); includeSubDomains$/)
  assert.ok(m, `unexpected HSTS value: ${HSTS}`)
  assert.ok(STAGES.includes(Number(m[1])), `max-age ${m[1]} is not a documented stage`)
  assert.equal(Number(m[1]), 86400, 'first release must use the 1-day stage')
  assert.ok(!/preload/i.test(HSTS), 'no preload')
  assert.equal(PAGE_HEADERS['Strict-Transport-Security'], HSTS)
  assert.equal(API_HEADERS['Strict-Transport-Security'], HSTS)
  const staticHsts = read('public/_headers').match(/Strict-Transport-Security:\s*(.+)/)[1].trim()
  assert.equal(staticHsts, HSTS, 'public/_headers')
  const nginxHsts = read('nginx-security-headers.conf').match(
    /add_header Strict-Transport-Security "([^"]+)" always;/,
  )[1]
  assert.equal(nginxHsts, HSTS, 'nginx-security-headers.conf')
  for (const f of ['public/_headers', 'nginx-security-headers.conf']) {
    assert.ok(!/preload/i.test(read(f)), `${f} must not preload`)
    assert.ok(!/max-age=31536000; includeSubDomains/.test(read(f)), `${f}: 1-year HSTS too early`)
  }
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

// public/_headers as { path: [lines] }, without comments.
function staticRules() {
  const rules = {}
  let path
  for (const line of read('public/_headers').split('\n')) {
    if (!line.trim() || line.trim().startsWith('#')) continue
    if (!/^\s/.test(line)) rules[(path = line.trim())] = []
    else rules[path].push(line.trim())
  }
  return rules
}

test('public/_headers applies exactly PAGE_HEADERS (and no-cache) to every static path', () => {
  const got = Object.fromEntries(
    staticRules()['/*'].map((l) => [
      l.slice(0, l.indexOf(':')),
      l.slice(l.indexOf(':') + 1).trim(),
    ]),
  )
  assert.deepEqual(got, { ...PAGE_HEADERS, 'Cache-Control': 'no-cache' })
})

// A tab must pick up a deploy at its next load (pages and index.html revalidate), while the
// content-hashed build files are cached for a year: the same on Cloudflare and on nginx.
test('pages are no-cache and only hashed /assets/ files are immutable, everywhere', () => {
  const rules = staticRules()
  assert.deepEqual(rules['/assets/*'], [
    '! Cache-Control',
    'Cache-Control: public, max-age=31536000, immutable',
  ])
  assert.deepEqual(Object.keys(rules), ['/*', '/assets/*'])

  const site = read('nginx-site.conf')
  // A location's body runs to its closing brace at the start of a line (a nested `types { }`
  // closes on the same line).
  const block = (loc) => site.slice(site.indexOf(loc), site.indexOf('\n}', site.indexOf(loc)))
  assert.match(
    block('location /assets/ {'),
    /add_header Cache-Control "public, max-age=31536000, immutable";/,
  )
  // A missing hashed file is a plain-text 404 that is never stored, never the app: no SPA
  // fallback under /assets/ (the same answer as the Worker's staticFallback).
  const assets = block('location /assets/ {')
  assert.match(assets, /^\s*try_files \$uri =404;$/m)
  assert.match(assets, /^\s*error_page 404 = @asset_missing;$/m)
  assert.doesNotMatch(assets, /index\.html|\$uri\.html|\$uri\//)
  const missing = block('location @asset_missing {')
  assert.match(missing, /^\s*types \{ \}$/m)
  assert.match(missing, /^\s*default_type text\/plain;$/m)
  assert.match(missing, /^\s*add_header Cache-Control "no-store" always;$/m)
  assert.match(missing, /^\s*include \/etc\/nginx\/nyc-security-headers\.conf;$/m)
  assert.match(missing, /^\s*return 404 "Not found\\n";$/m)
  assert.doesNotMatch(missing, /immutable|index\.html|try_files/)
  assert.match(block('location = /index.html {'), /add_header Cache-Control "no-cache";/)
  assert.match(block('location / {'), /add_header Cache-Control "no-cache";/)
  assert.equal((site.match(/add_header Cache-Control "[^"]*immutable/g) ?? []).length, 1)
})

test('the self-hosted nginx origin sends the same headers', () => {
  const conf = read('nginx-security-headers.conf')
  for (const [k, v] of Object.entries(PAGE_HEADERS)) {
    assert.ok(conf.includes(`add_header ${k} "${v}" always;`), k)
  }
  const site = read('nginx-site.conf')
  // Locations with their own add_header must re-include the headers (nginx drops inherited ones).
  for (const loc of ['location /assets/', 'location @asset_missing', 'location = /index.html']) {
    const body = site.slice(site.indexOf(loc), site.indexOf('\n}', site.indexOf(loc)))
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

test('changed filters have their own per-visitor limit and the same cap on open streams', () => {
  const block = read('nginx-site.conf').match(/location \^~ \/rag-api\/filters\/ \{([\s\S]*?)\n\}/)[1]
  assert.match(read('nginx.conf'), /limit_req_zone \$binary_remote_addr zone=filters:10m rate=60r\/m;/)
  for (const d of ['limit_req zone=filters burst=30 nodelay;', 'limit_req_status 429;', 'limit_conn chat_streams 24;',
    'proxy_buffering off;', 'proxy_cache off;', 'client_max_body_size 16k;']) {
    assert.ok(block.includes(d), d)
  }
  assert.doesNotMatch(block, /zone=chat[ _]/) // a question's limits are the model quota's
})
