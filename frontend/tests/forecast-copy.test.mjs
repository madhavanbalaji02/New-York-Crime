// Wording around the forecasts: counts of reported complaints, honest about ranges, and an
// example question that names one area, one crime type and dates that have not passed.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { horizonText } from '../src/horizon.ts'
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

test('no page claims a range held at horizons where it did not, or was not checked', () => {
  const src = (path) =>
    readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8').replace(/\s+/g, ' ')
  for (const path of [
    'pages/OverviewPage.tsx',
    'pages/ForecastPage.tsx',
    'pages/ChatPage.tsx',
    'pages/CaseStudyPage.tsx',
    'components/ForecastStrip.tsx',
    'components/ForecastWeekChart.tsx',
    'components/TrendChart.tsx',
    'seo/routes.mjs',
  ]) {
    assert.doesNotMatch(
      src(path),
      /days? in (five|5)|real days landed inside|not yet been established/,
      path,
    )
  }
})

test('the horizon counts days from the data cutoff', () => {
  assert.equal(
    horizonText('2026-09-30', [{ date: '2026-12-24' }, { date: '2026-12-30' }]),
    '85 to 91 days past the data cutoff',
  )
  assert.match(page('OverviewPage.tsx'), /Data cutoff.*Forecast horizon/)
  assert.match(page('ForecastPage.tsx'), /horizonText\(lastUpdated, forecast\)/)
})

test('the case study says which forecasts are direct and which are recursive', () => {
  assert.match(page('CaseStudyPage.tsx'), /crime-type forecasts instead use one direct model/)
  assert.match(
    page('CaseStudyPage.tsx'),
    /Borough totals, in the chat, are point forecasts without a range/,
  )
  assert.match(page('CaseStudyPage.tsx'), /id="horizon-evaluation"/)
  assert.match(page('CaseStudyPage.tsx'), /backtest on December 23, 2026/)
  assert.match(page('CaseStudyPage.tsx'), /LINKS\.horizonBacktest/)
  assert.match(page('CaseStudyPage.tsx'), /has not been rerun independently/)
  assert.match(page('CaseStudyPage.tsx'), /feeding each forecast into the next/)
})

test('both pages say what the ranges are and that they cannot be added up', () => {
  for (const name of ['ForecastPage.tsx', 'ChatPage.tsx']) {
    assert.match(page(name), /targets? 80% coverage/, name)
    assert.match(page(name), /Daily ranges cannot be added to create a weekly range\./, name)
    assert.match(page(name), /reported complaint counts/, name)
  }
  assert.match(page('ChatPage.tsx'), /specify one area, one crime type and exact dates/)
})
