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
      'important figures using the underlying data and query details.',
  )
})

test('the notice describes the question box and is not announced as an alert', () => {
  const box = flat.match(/<textarea.*?\/>/)?.[0] ?? ''
  assert.match(box, /aria-describedby="chat-scope-notice"/)
  assert.doesNotMatch(notice[0], /role="(alert|status)"|aria-live/)
})

test('the notice is inside the question box, which stays on screen on every device', () => {
  const form = flat.match(/<form className="composer".*?<\/form>/)?.[0] ?? ''
  assert.ok(form.includes(notice[0]))
  const css = readFileSync(new URL('../src/index.css', import.meta.url), 'utf8')
  assert.match(css.match(/^\.composer \{[^}]*\}/m)[0], /position: sticky/)
  assert.doesNotMatch(css, /chat-scope-notice[^{]*\{[^}]*display: none/)
})

test('an answer shows the data and query the notice points to', () => {
  const answer = readFileSync(
    new URL('../src/components/chat/AssistantMessage.tsx', import.meta.url),
    'utf8',
  )
  assert.match(answer, /<summary>Data &amp; query<\/summary>/)
})
