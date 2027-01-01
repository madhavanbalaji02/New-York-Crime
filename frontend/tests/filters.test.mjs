// The filters beside an answer (src/chat/filters.ts): what one edit changes and what it leaves alone.
// Values and combinations are the server's to judge (rag/tests/test_filters.py).
// Run with: node --test tests/*.test.mjs

import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as f from '../src/chat/filters.ts'
import { streamChat } from '../src/chat/stream.ts'

const START = {
  records: 'complaints', measure: 'count', areas: [], together: false, left_out: [], crimes: [], severity: null,
  completed: null, subway: false, start: '2025-01-01', end: '2025-12-31', sex: null, age: null, split: [],
  compare_year: null, order: null, rows: null,
}
const OPTIONS = {
  words: {
    records: { complaints: 'Reported crimes', arrests: 'Arrests' },
    measure: { count: 'Count', share: 'Share' },
    sex: { Female: 'Women' },
    split: { borough: 'Borough', month: 'Month' },
    order: { most: 'Most first' },
  },
  areas: {
    borough: [{ id: 'BROOKLYN', name: 'Brooklyn', borough: 'Brooklyn' }, { id: 'QUEENS', name: 'Queens', borough: 'Queens' }],
    precinct: [{ id: '75', name: '75th Precinct', borough: 'Brooklyn' }],
  },
  data_from: '2006-01-01', data_through: '2026-11-27', max_areas: 6, max_rows: 50, start: START,
}
const area = (id, kind = 'borough') => ({ kind, id })
// Every line set, so that one that is lost by an edit of another is seen.
const FULL = {
  records: 'arrests', measure: 'share', areas: [area('BROOKLYN'), area('QUEENS')], together: true,
  left_out: [area('75', 'precinct')], crimes: ['Robbery'], severity: 'Felony', completed: false, subway: true,
  start: '2024-03-01', end: '2024-05-31', sex: 'Female', age: '25-44', split: ['borough', 'month'],
  compare_year: 2023, order: 'most', rows: 5,
}

test('every field of the state belongs to exactly one line', () => {
  assert.deepEqual(Object.values(f.FIELDS).flat().sort(), Object.keys(START).sort())
  assert.deepEqual(f.changedKeys(START, FULL), f.KEYS)
  assert.deepEqual(f.changedKeys(FULL, FULL), [])
})

test('removing one filter leaves all the others as they were', () => {
  for (const key of f.KEYS) {
    const after = f.removed(FULL, key)
    if (!f.removable(key)) {
      assert.deepEqual(after, FULL)
      continue
    }
    assert.equal(f.isSet(after, key), false, key)
    // An order has nothing to order once the breakdown is gone.
    assert.deepEqual(f.changedKeys(FULL, after), key === 'split' ? ['split', 'order'] : [key])
  }
  assert.deepEqual(f.KEYS.filter((k) => !f.removable(k)), ['records', 'measure', 'dates'])
})

test('undoing one change keeps the other edits', () => {
  for (const key of f.KEYS) {
    const after = f.restored(FULL, START, key)
    assert.deepEqual(f.changedKeys(FULL, after), [key])
    assert.ok(!f.changedKeys(START, after).includes(key))
  }
})

test('the change is told in words, both sides of it', () => {
  const before = { ...START, areas: [area('BROOKLYN')] }
  const after = { ...before, areas: [area('QUEENS')], sex: 'Female', start: '2024-01-01', end: '2024-12-31' }
  assert.equal(
    f.changeText(before, after, OPTIONS),
    'Changed filters\nPlace: Brooklyn → Queens\nDates: 2025 → 2024\nSex: Any → Women',
  )
  assert.equal(
    f.changeText(null, before, OPTIONS),
    'Chosen filters\nRecords: Reported crimes\nMeasure: Count\nPlace: Brooklyn\nDates: 2025',
  )
  assert.equal(f.changeText(before, before, OPTIONS), 'Same filters again')
  assert.equal(f.valueText(FULL, 'dates', OPTIONS), 'Mar 1, 2024 to May 31, 2024')
  assert.equal(f.valueText({ ...START, areas: [area('NOWHERE')] }, 'areas', OPTIONS), 'NOWHERE')
})

test('the current year ends where the data ends, and is not called a full year', () => {
  assert.deepEqual(f.yearDates(2026, OPTIONS), { start: '2026-01-01', end: '2026-11-27' })
  const state = { ...START, ...f.yearDates(2026, OPTIONS) }
  assert.equal(f.wholeYear(state, OPTIONS), 2026)
  assert.equal(f.valueText(state, 'dates', OPTIONS), 'Jan 1, 2026 to Nov 27, 2026')
})

test('comparison years: any earlier one for a whole year, else the year before, else none', () => {
  assert.deepEqual(f.compareYears({ ...START, ...f.yearDates(2008, OPTIONS) }, OPTIONS), [2007, 2006])
  assert.deepEqual(f.compareYears(FULL, OPTIONS), [2023])
  assert.deepEqual(f.compareYears({ ...START, ...f.yearDates(2006, OPTIONS) }, OPTIONS), [])
  assert.deepEqual(f.compareYears({ ...START, start: '2024-06-01' }, OPTIONS), [])
})

test('changed filters are sent whole, to their own address, without a message', async () => {
  const calls = []
  const real = globalThis.fetch
  globalThis.fetch = async (url, init) => {
    calls.push([url, JSON.parse(init.body)])
    return new Response('event: done\ndata: {"outcome": "answered"}\n\n', { status: 200 })
  }
  try {
    const events = []
    await streamChat({ filters: FULL, thread_id: 't' }, (e) => events.push(e))
    await streamChat({ message: 'q', thread_id: 't' }, () => {})
    assert.deepEqual(calls[0], ['/rag-api/filters/apply', { filters: FULL, thread_id: 't' }])
    assert.deepEqual(calls[1], ['/rag-api/chat', { message: 'q', thread_id: 't' }])
    assert.deepEqual(events, ['done'])
  } finally {
    globalThis.fetch = real
  }
})

test('the lists are read once, and read again after a failure', async () => {
  const real = globalThis.fetch
  let n = 0
  globalThis.fetch = async () => (++n === 1 ? new Response('', { status: 503 }) : Response.json(OPTIONS))
  try {
    await assert.rejects(f.loadOptions())
    assert.deepEqual(await f.loadOptions(), OPTIONS)
    await f.loadOptions()
    assert.equal(n, 2)
  } finally {
    globalThis.fetch = real
  }
})

test('grey choices come with the reason, once for each reason', () => {
  const words = { a: 'Age', b: 'Borough', c: 'Crime' }
  assert.equal(f.whyNot({}, words), null)
  assert.equal(f.whyNot({ a: 'No ages here.' }, words, ['a']), null) // the chosen one is not grey
  assert.equal(f.whyNot({ a: 'None.', b: 'None.', c: 'None.' }, words, [null]), 'None.')
  assert.equal(f.whyNot({ a: 'No ages here.', b: 'No ages here.' }, words), 'Not available now: Age, Borough. No ages here.')
  assert.equal(f.whyNot({ a: 'One.', b: 'Two.' }, words), 'Not available now: Age. One. Not available now: Borough. Two.')
  assert.equal(f.whyNot({ a: 'One.', b: 'Two.', c: 'Two.' }, words), 'Not available now: Age. One. Not available now: Borough, Crime. Two.')
  assert.equal(f.whyNot({ a: 'The shooting records have no breakdown by age group.', b: 'The shooting records have no breakdown by borough.' }, words),
    'Not available now: Age, Borough. The shooting records have no such breakdown.')
})
