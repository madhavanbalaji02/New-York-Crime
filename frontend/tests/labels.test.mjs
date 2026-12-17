// Regression tests for user-facing wording (run with `npm test`).
import assert from 'node:assert/strict'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { test } from 'node:test'

const SRC = new URL('../src/', import.meta.url).pathname

function files(dir) {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name)
    return statSync(p).isDirectory() ? files(p) : /\.(tsx?|css)$/.test(name) ? [p] : []
  })
}
const sources = files(SRC).map((p) => [p, readFileSync(p, 'utf8')])

test('records are labelled as starting in 2006, never 2001', () => {
  for (const [p, text] of sources) {
    assert.ok(!/since 2001/i.test(text), `${p} still says "since 2001"`)
  }
  const views = readFileSync(join(SRC, 'components/chat/ResultViews.tsx'), 'utf8')
  const message = readFileSync(join(SRC, 'components/chat/AssistantMessage.tsx'), 'utf8')
  assert.match(views, /since 2006/)
  assert.match(message, /since 2006/)
})

test('no safety score or safe/dangerous wording is shown', () => {
  for (const [p, text] of sources) {
    assert.ok(!/Safety score/i.test(text), `${p} shows a safety score`)
    assert.ok(!/row\('Safety'/.test(text), `${p} has a Safety tooltip row`)
    assert.ok(!/\.safety_score\b/.test(text), `${p} reads safety_score`)
    if (!p.endsWith('.css')) {
      assert.ok(!/['">]\s*(Safest|Most dangerous)\b/i.test(text), `${p} labels areas safe/dangerous`)
    }
  }
})
