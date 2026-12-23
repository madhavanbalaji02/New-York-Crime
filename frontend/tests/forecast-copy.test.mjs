// Wording around the forecasts: counts of reported complaints, honest about ranges, and an
// example question that names one area, one crime type and dates that have not passed.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { forecastExample, suggestedQuestions } from '../src/chat/examples.ts'

const page = (name) =>
  readFileSync(new URL(`../src/pages/${name}`, import.meta.url), 'utf8').replace(/\s+/g, ' ')

test('the forecast example covers the next seven days', () => {
  assert.equal(
    forecastExample('2026-12-23'),
    'Forecast robbery complaints for the 75th Precinct from December 24 through December 30, 2026.',
  )
  assert.equal(
    forecastExample('2026-12-27'),
    'Forecast robbery complaints for the 75th Precinct from December 28, 2026 through January 3, 2027.',
  )
  assert.ok(suggestedQuestions('2026-12-23').includes(forecastExample('2026-12-23')))
})

test('both pages say what the ranges are and that they cannot be added up', () => {
  for (const name of ['ForecastPage.tsx', 'ChatPage.tsx']) {
    assert.match(page(name), /80% daily likely range/, name)
    assert.match(page(name), /Daily ranges cannot be added to create a weekly range\./, name)
    assert.match(page(name), /reported complaint counts/, name)
  }
  assert.match(page('ChatPage.tsx'), /specify one area, one crime type and exact dates/)
})
