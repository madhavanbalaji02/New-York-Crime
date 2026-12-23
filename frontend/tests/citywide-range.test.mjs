// Citywide forecasts are shown without a range; every other range stays. The real pages are
// rendered with an API answer that still carries citywide bounds, so what is tested is that the
// page drops them. Recharts is replaced by elements that print the marks and data they get.
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { Writable } from 'node:stream'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import { renderRoute } from '../scripts/prerender.mjs'
import { ROUTES, routeFor } from '../src/seo/routes.mjs'

const root = fileURLToPath(new URL('..', import.meta.url))
const day = (iso, n) => new Date(Date.parse(iso) + n * 86_400_000).toISOString().slice(0, 10)
const today = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(new Date())
const cutoff = day(today, -84) // the seven days shown are then 85 to 91 days past it

// The API as it is: bounds and coverage for the city as well as for an area.
const trend = (area) => ({
  granularity: 'neighborhood',
  geography_id: area,
  last_actual_date: cutoff,
  actual: Array.from({ length: 28 }, (_, i) => ({ date: day(cutoff, i - 27), count: 1500 + i })),
  predicted: Array.from({ length: 91 }, (_, i) => ({
    date: day(cutoff, i + 1),
    count: 1400,
    low: 1111,
    high: 1777,
  })),
  forecast_range: { coverage: 0.8, horizon_days: 60, origin_date: day(cutoff, -60) },
})
const item = (kind, type) => ({
  area_id: 'BK0101',
  area_name: 'Greenpoint',
  crime_type: type,
  crime_type_kind: kind,
  predicted_count: 5.5,
  predicted_count_low: 3.3,
  predicted_count_high: 8.8,
})
const snapshot = {
  target_date: day(today, 1),
  items: [item('total', 'total_count'), item('specific', 'Robbery')],
}

const MARKS = [
  'Area',
  'Line',
  'CartesianGrid',
  'ReferenceLine',
  'XAxis',
  'YAxis',
  'Bar',
  'BarChart',
]
const STUBS = {
  recharts: `import { createElement as h } from 'react'
    export const ResponsiveContainer = ({ children }) => h('div', null, children)
    export const ComposedChart = ({ data, children }) => h('div', { 'data-rows': JSON.stringify(data) }, children)
    export const Tooltip = ({ content }) => { (globalThis.__tooltips ??= []).push(content); return null }
    ${MARKS.map((m) => `export const ${m} = ({ dataKey }) => h('i', { 'data-mark': '${m}:' + dataKey })`).join(';')}`,
  useApi: `export const useApi = (url) => ({ data: url ? globalThis.__api(url) : undefined, loading: false })`,
  CrimeMap: `export const CrimeMap = () => null`,
}

// React's advice about useLayoutEffect on a server does not matter here: nothing hydrates.
const consoleError = console.error
console.error = (...args) => {
  if (!String(args[0]).includes('useLayoutEffect does nothing on the server')) consoleError(...args)
}

let server, React, renderToPipeableStream, MemoryRouter
before(async () => {
  server = await createServer({
    root,
    configFile: false,
    appType: 'custom',
    logLevel: 'error',
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
    ssr: { noExternal: ['recharts'] }, // so the stand-in below is used
    plugins: [
      {
        name: 'stubs',
        enforce: 'pre',
        resolveId: (id) => {
          const name = id.split('/').pop()
          return Object.hasOwn(STUBS, name) ? `\0stub:${name}` : null
        },
        load: (id) => (id.startsWith('\0stub:') ? STUBS[id.slice(6)] : null),
      },
    ],
  })
  React = await import('react')
  ;({ renderToPipeableStream } = await import('react-dom/server'))
  ;({ MemoryRouter } = await import('react-router'))
})
after(() => server?.close())

const render = (Component, props = {}) =>
  new Promise((resolve, reject) => {
    let html = ''
    const sink = new Writable({
      write(chunk, _, done) {
        html += chunk
        done()
      },
    })
    sink.on('finish', () =>
      resolve(html.replaceAll('<!-- -->', '').replaceAll('&quot;', '"').replace(/\s+/g, ' ')),
    )
    const app = React.createElement(MemoryRouter, null, React.createElement(Component, props))
    const stream = renderToPipeableStream(app, {
      onAllReady: () => stream.pipe(sink),
      onError: reject,
    })
  })
const load = (path) => server.ssrLoadModule(path)
const api = (url) => {
  if (url.includes('/trend/')) return trend(null)
  if (url.includes('/studio/')) return snapshot
  return undefined
}
const page = async (name) => {
  globalThis.__api = api
  globalThis.__tooltips = []
  return render((await load(`/src/pages/${name}.tsx`))[name])
}

const NO_BOUNDS = /1,?111|1,?777/
const NO_CLAIM =
  /likely range \(|Likely”|likely 1|80% likely|days in (five|5)|targets 80% coverage\. Pick/i

for (const name of ['OverviewPage', 'ForecastPage']) {
  test(`${name}: the citywide forecast has no band, bounds or coverage claim`, async () => {
    const html = await page(name)
    assert.match(html, /data-mark="Line:(forecast|predicted)"/, 'the point forecast is still drawn')
    assert.match(html, /1,?400/, 'the point forecast is still in the table')
    assert.doesNotMatch(html, /data-mark="Area:/)
    assert.doesNotMatch(html, /class="band-key"/)
    assert.doesNotMatch(html, NO_BOUNDS)
    assert.doesNotMatch(html, NO_CLAIM)
    // the tooltips, given the rows the chart was given
    const rows = [...html.matchAll(/data-rows="(\[.*?\])"/g)].flatMap((m) => JSON.parse(m[1]))
    assert.ok(rows.length > 0)
    assert.ok(rows.every((r) => !('range' in r) && !('low' in r) && !('high' in r)))
    for (const Content of globalThis.__tooltips) {
      const row = rows.at(-1)
      const payload = [{ dataKey: 'predicted', value: 1400, payload: row }]
      const tip = await render(Content, { active: true, label: row.date, payload })
      assert.match(tip, /1,?400/)
      assert.doesNotMatch(tip, /range/i)
    }
  })

  test(`${name}: says what the citywide figures are, with the cutoff and horizon`, async () => {
    const html = await page(name)
    assert.match(html, /Experimental expected baseline\./)
    assert.match(
      html,
      /Citywide values are experimental point forecasts of reported complaints\. A defensible uncertainty range is not currently available for this series\./,
    )
    assert.match(html, /did not achieve its intended 80% coverage, so it is not shown/)
    assert.match(html, /href="\/case-study#horizon-evaluation"/)
    assert.match(html, /85 to 91 days past the data cutoff/)
    const { formatFullDate } = await load('/src/format.ts')
    assert.ok(html.includes(formatFullDate(cutoff)))
  })
}

test('the overview chart is described to screen readers without a coverage claim', async () => {
  const label = (await page('OverviewPage')).match(/role="img" aria-label="([^"]*)"/)[1]
  assert.match(label, /experimental point forecasts without an uncertainty range/)
  assert.doesNotMatch(label, /80|likely|coverage/)
})

test('an area total keeps its band, legend, table column and day ranges', async () => {
  const { withoutCityRange } = await load('/src/cityForecast.ts')
  const { forecastDays } = await load('/src/forecast.ts')
  const area = trend('BK0101')
  assert.equal(withoutCityRange(area), area)
  const { TrendChart } = await load('/src/components/TrendChart.tsx')
  const chart = await render(TrendChart, {
    data: area,
    loading: false,
    scopeLabel: 'Greenpoint',
    today,
  })
  assert.match(chart, /data-mark="Area:range"/)
  assert.match(chart, /class="band-key"/)
  assert.match(chart, /<th class="num">Likely range<\/th>/)
  assert.match(chart, /1,111–1,777/)
  assert.doesNotMatch(chart, /Citywide values/)
  const { ForecastStrip } = await load('/src/components/ForecastStrip.tsx')
  const strip = await render(ForecastStrip, {
    days: forecastDays(area, today),
    ready: true,
    loading: false,
    citywide: false,
    scopeLabel: 'Greenpoint',
    selectedDate: null,
    onSelect() {},
  })
  assert.equal(strip.match(/likely 1,111–1,777/g).length, 7)
  assert.doesNotMatch(strip, /Citywide values/)
})

test('crime-type ranges stay, and only neighborhood ones are called wide and experimental', async () => {
  globalThis.__api = api
  const { CrimeTypeTable } = await load('/src/components/CrimeTypeTable.tsx')
  const table = (granularity, area) =>
    render(CrimeTypeTable, {
      granularity,
      area,
      totals: { data: snapshot, loading: false },
      date: null,
    })
  for (const granularity of ['precinct', 'council_district', 'neighborhood']) {
    const html = await table(granularity, { id: '1', name: 'Area' })
    assert.equal(html.match(/3\.3 – 8\.8/g).length, 2, granularity)
    assert.equal(
      /Crime-type ranges for neighborhoods are comparatively wide and experimental/.test(html),
      granularity === 'neighborhood',
      granularity,
    )
    assert.match(await table(granularity, null), /3\.3 – 8\.8/, 'area totals keep their range')
  }
})

test('the holiday note is cautious and appears only for December 24 to 30', async () => {
  const { CityForecastNote } = await load('/src/components/CityForecastNote.tsx')
  const note = (...dates) => render(CityForecastNote, { days: dates.map((date) => ({ date })) })
  const text =
    /In historical backtests, forecasts for the December 24–30 period tended to run high\./
  assert.match(await note('2026-12-24', '2026-12-30'), text)
  assert.match(await note('2026-12-18', '2026-12-24'), text)
  assert.match(await note('2026-12-30', '2027-01-05'), text)
  assert.doesNotMatch(await note('2026-12-17', '2026-12-23'), text)
  assert.doesNotMatch(await note('2026-12-31', '2027-01-06'), text)
})

test('the first HTML carries the corrected language', () => {
  const pages = [renderRoute(readFileSync(`${root}/index.html`, 'utf8'), routeFor('/forecasts'))]
  if (existsSync(`${root}/dist/forecasts.html`))
    pages.push(readFileSync(`${root}/dist/forecasts.html`, 'utf8'))
  for (const html of pages) {
    assert.match(html, /Citywide values are experimental point forecasts without a range\./)
    assert.doesNotMatch(html, /days in five|80% likely|80% coverage/)
  }
})

test('the structured data offers ranges for single areas only', () => {
  const template = readFileSync(`${root}/index.html`, 'utf8')
  for (const route of ROUTES) {
    const html = renderRoute(template, route)
    if (html.includes('likely ranges')) assert.match(html, /with likely ranges for single areas/)
  }
})

test('the citywide note is readable in light and dark', () => {
  const css = readFileSync(`${root}/src/index.css`, 'utf8')
  assert.match(css, /\.city-forecast-note \{[^}]*color: var\(--text-secondary\)/)
  // light first, then dark; the light card is white at 90% opacity over a pale page
  const values = (name) =>
    [...css.matchAll(new RegExp(`\\n  --${name}: (#[0-9a-f]{6}|rgba\\([^)]*\\));`, 'g'))].map(
      ([, v]) =>
        v.startsWith('#')
          ? v
          : `#${v
              .match(/\d+/g)
              .slice(0, 3)
              .map((n) => Number(n).toString(16).padStart(2, '0'))
              .join('')}`,
    )
  const lum = (hex) => {
    const [r, g, b] = [1, 3, 5].map((i) => {
      const c = parseInt(hex.slice(i, i + 2), 16) / 255
      return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
    })
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }
  const [text, card] = [values('text-secondary'), values('card')]
  assert.ok(text.length >= 2 && card.length >= 2, 'both themes define their colours')
  for (const i of [0, 1]) {
    const [hi, lo] = [lum(text[i]), lum(card[i])].sort((a, b) => b - a)
    assert.ok((hi + 0.05) / (lo + 0.05) >= 4.5, `${text[i]} on ${card[i]}`)
  }
})
