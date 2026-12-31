// The temporary notice about place and location filters: exact wording, always on the page (not
// only before the first question), tied to the question box, and not an interruption.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

const page = readFileSync(new URL('../src/pages/ChatPage.tsx', import.meta.url), 'utf8')
const flat = page.replace(/\s+/g, ' ')
const notice = flat.match(/<p id="chat-scope-notice"[^>]*>(.*?)<\/p>/)

test('the notice has the approved wording', () => {
  assert.equal(
    notice?.[1].trim(),
    'AI-generated answers may occasionally misinterpret geographic or location filters. Verify ' +
      'important figures using the Query tab and underlying data.',
  )
})

test('the notice describes the question box and is not announced as an alert', () => {
  const box = flat.match(/<textarea.*?\/>/)?.[0] ?? ''
  assert.match(box, /aria-describedby="chat-scope-notice"/)
  assert.doesNotMatch(notice[0], /role="(alert|status)"|aria-live/)
})

test('the notice stays on the page during a conversation', () => {
  const before = flat.slice(0, notice.index)
  assert.ok(before.lastIndexOf('</form>') > before.lastIndexOf('{empty &&'))
})

test('the Query tab the notice points to exists', () => {
  const src = (name) =>
    readFileSync(new URL(`../src/components/chat/${name}`, import.meta.url), 'utf8')
  // A tab in the expanded chart view; under an answer the same query is in "Data & query".
  assert.match(src('ChartPanel.tsx'), /'Query'/)
  assert.match(src('AssistantMessage.tsx'), /<summary>Data &amp; query<\/summary>/)
})
