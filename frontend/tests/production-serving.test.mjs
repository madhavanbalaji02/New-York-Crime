// Production is served by nginx (container) or Cloudflare static assets, never by Vite's dev
// server: the dev server is for local development only and must not be reachable in production.
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { test } from 'node:test'

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8')

test('the production image serves the built bundle from nginx', () => {
  const dockerfile = read('../Dockerfile')
  const stages = dockerfile.split(/^FROM /m).slice(1)
  const last = stages[stages.length - 1]
  assert.match(last, /^nginx:/)
  assert.match(last, /COPY --from=build \/app\/dist /)
  assert.doesNotMatch(last, /\bvite\b|npm run dev|npm run preview/)
})

test('no compose file runs the Vite dev or preview server', () => {
  const infra = new URL('../../infra/', import.meta.url)
  const files = readdirSync(infra).filter((f) => f.endsWith('.yml'))
  files.push(
    ...readdirSync(new URL('proxmox/', infra))
      .filter((f) => f.endsWith('.yml'))
      .map((f) => `proxmox/${f}`),
  )
  for (const f of files) {
    // Commands only: comments may mention the local dev server.
    const text = readFileSync(new URL(f, infra), 'utf8')
      .split('\n')
      .map((line) => line.replace(/(^|\s)#.*$/, ''))
      .join('\n')
    assert.doesNotMatch(
      text,
      /npm run (dev|preview)|\bvite (dev|preview|serve)\b|command:.*\bvite\b/i,
      f,
    )
  }
})

test('the dev server only listens locally and hashed assets get one cache header', () => {
  assert.doesNotMatch(read('../vite.config.ts'), /host:\s*(true|'0\.0\.0\.0')/)
  const site = read('../nginx-site.conf')
  const assets = site.slice(
    site.indexOf('location /assets/'),
    site.indexOf('}', site.indexOf('location /assets/')),
  )
  assert.doesNotMatch(assets, /^\s*expires\s/m)
  assert.match(assets, /Cache-Control "public, max-age=31536000, immutable"/)
})
