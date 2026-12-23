// Changes between two counts: the thresholds, and the three places that show them, rendered as
// the page renders them. "1 to 5" must never reach a reader as +400%.
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { Writable } from 'node:stream'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'

const root = fileURLToPath(new URL('..', import.meta.url))
const STUBS = {
  recharts: `import { createElement as h } from 'react'
    const none = () => null
    export { none as Area, none as Bar, none as BarChart, none as CartesianGrid, none as ComposedChart,
      none as Line, none as ReferenceLine, none as ResponsiveContainer, none as Tooltip, none as XAxis, none as YAxis }`,
  useApi: `export const useApi = (url) => ({ data: url ? globalThis.__countApi(url) : undefined, loading: false })`,
  CrimeMap: `export const CrimeMap = () => null`,
}

let server, React, renderToPipeableStream, MemoryRouter, policy
before(async () => {
  server = await createServer({
    root,
    configFile: false,
    appType: 'custom',
    logLevel: 'error',
    server: { middlewareMode: true, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true },
    ssr: { noExternal: ['recharts'] },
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
  policy = await server.ssrLoadModule('/src/countChange.ts')
})
after(() => server?.close())

const render = (Component, props = {}, url = '/') =>
  new Promise((resolve, reject) => {
    let html = ''
    const sink = new Writable({
      write(chunk, _, done) {
        html += chunk
        done()
      },
    })
    sink.on('finish', () => resolve(html.replaceAll('<!-- -->', '').replace(/\s+/g, ' ')))
    const app = React.createElement(
      MemoryRouter,
      { initialEntries: [url] },
      React.createElement(Component, props),
    )
    const stream = renderToPipeableStream(app, {
      onAllReady: () => stream.pipe(sink),
      onError: reject,
    })
  })
const load = (path) => server.ssrLoadModule(path)

// React's advice about useLayoutEffect on a server does not matter here: nothing hydrates.
const consoleError = console.error
console.error = (...args) => {
  if (!String(args[0]).includes('useLayoutEffect does nothing on the server')) consoleError(...args)
}

// [earlier, current, basis, difference, percentage or null]
const CASES = [
  [0, 5, 'small-count', '+5', null],
  [1, 5, 'small-count', '+4', null],
  [5, 1, 'small-count', '−4', null],
  [19, 30, 'small-count', '+11', null],
  [20, 30, 'small-base', '+10', '+50%'],
  [49, 60, 'small-base', '+11', '+22%'],
  [50, 60, 'normal', '+10', '+20%'],
  [100, 90, 'normal', '−10', '−10%'],
  [0, 0, 'small-count', 'no change', null],
  [7, 7, 'small-count', 'no change', null],
  [30, 30, 'small-base', 'no change', null],
  [80, 80, 'normal', 'no change', null],
]
const MISSING = [
  [null, 5],
  [5, null],
  [undefined, 5],
  [null, null],
  [NaN, 5],
]

// ---- The policy ----------------------------------------------------------------------------

for (const [earlier, current, basis, difference, percent] of CASES) {
  test(`${earlier} → ${current} is ${basis}`, () => {
    const change = policy.countChange(earlier, current)
    assert.equal(change.basis, basis)
    assert.equal(policy.formatDifference(change.difference), difference)
    if (basis === 'small-count') assert.ok(!('percent' in change), 'no percentage to show')
    else assert.equal(policy.formatPercentChange(change.percent), percent)
    const spoken = policy.describeCountChange(change, 'a year earlier')
    assert.equal(spoken.includes('%'), percent !== null)
    assert.ok(spoken.startsWith(`${current}, `) && spoken.includes(` ${earlier} a year earlier`))
    assert.doesNotMatch(spoken, /Infinity|NaN|undefined|null/)
  })
}

test('a missing count is not a zero', () => {
  for (const [earlier, current] of MISSING) {
    assert.deepEqual(policy.countChange(earlier, current), { basis: 'missing' })
  }
  assert.equal(policy.describeCountChange({ basis: 'missing' }), 'No comparison available.')
})

// ---- What readers see ----------------------------------------------------------------------

const row = (category, week_prev, week, is_major = true) => ({
  category,
  is_major,
  week,
  week_prev,
  d28: week,
  d28_prev: week_prev,
  ytd: week,
  ytd_prev: week_prev,
})
const report = (rows) => ({
  report: {
    area_type: 'city',
    area_id: 'city',
    area_name: 'Citywide',
    week_start: '2026-12-14',
    week_end: '2026-12-20',
    year: 2026,
    rows,
    source_url: 'https://example.org/report.pdf',
  },
})
const compstat = (rows) =>
  (globalThis.__countApi = (url) => (url.includes('/compstat') ? report(rows) : undefined))

// Visible text and the sentence for screen readers, apart
const split = (html) => ({
  spoken: [...html.matchAll(/<span class="visually-hidden">([^<]*)<\/span>/g)].map((m) => m[1]),
  seen: html
    .replace(/<span class="visually-hidden">[^<]*<\/span>/g, '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' '),
})
const cardOf = (html, label) => {
  const at = html.indexOf(`<p class="stat-label">${label}</p>`)
  assert.notEqual(at, -1, `no "${label}" card`)
  return html.slice(at, html.indexOf('</div>', at))
}
const weekCell = async (earlier, current) => {
  compstat([row('Murder', earlier, current)])
  const { CompstatCard } = await load('/src/components/CompstatCard.tsx')
  const html = await render(CompstatCard, { granularity: 'precinct', area: null })
  return html.match(/<td.*?<\/td>/)[0]
}
const areaCell = async (earlier, current) => {
  const change_pct = earlier ? Math.round((1000 * (current - earlier)) / earlier) / 10 : null
  const profile = {
    borough: 'Brooklyn',
    neighborhood: { id: 'BK0101', name: 'Greenpoint', population: 40000 },
    window_start: '2025-10-01',
    data_through: '2026-09-30',
    rates: [],
    top_types: [{ crime_type: 'Murder', complaints: current, previous: earlier, change_pct }],
    monthly: [],
    forecast: [],
    shootings_12m: 0,
    nearest_station: null,
  }
  globalThis.__countApi = () => profile
  const { AreaPage } = await load('/src/pages/AreaPage.tsx')
  const html = await render(AreaPage, {}, '/area?lat=40.7&lon=-73.9')
  return html.match(/<td>Murder<\/td>.*?<\/tr>/)[0]
}

for (const [earlier, current, basis, difference, percent] of CASES) {
  test(`tables: ${earlier} → ${current}`, async () => {
    for (const cell of [await weekCell(earlier, current), await areaCell(earlier, current)]) {
      const { seen, spoken } = split(cell)
      assert.equal(spoken.length, 1)
      assert.doesNotMatch(cell, /Infinity|NaN|>new</)
      if (basis === 'normal') {
        assert.ok(seen.includes(percent ?? 'no change'), seen)
        continue
      }
      assert.ok(seen.includes(`${earlier} → ${current}`), seen)
      assert.ok(seen.includes(difference), seen)
      assert.equal(seen.includes('%'), percent !== null, seen)
      if (percent) assert.ok(seen.includes(`${percent}, small base`), seen)
      assert.doesNotMatch(cell, /delta-(up|down)/)
    }
  })
}

test('tables: a missing count shows no change and no zero', async () => {
  for (const [earlier, current] of [
    [null, 5],
    [5, null],
  ]) {
    const { seen } = split(await weekCell(earlier, current))
    assert.match(seen, /no comparison/)
    assert.doesNotMatch(seen, /→|%|\+|−|\b0\b/)
    assert.ok(seen.includes(current === null ? '—' : '5'))
  }
})

test('tables explain the rule, and the weekly table keeps the earlier count as a tooltip', async () => {
  assert.match(await weekCell(1, 5), /title="A year earlier: 1"/)
  compstat([row('Murder', 1, 5)])
  const { CompstatCard } = await load('/src/components/CompstatCard.tsx')
  const html = await render(CompstatCard, { granularity: 'precinct', area: null })
  assert.ok(html.includes(policy.TABLE_NOTE))
})

const overview = async (rows) => {
  compstat(rows)
  return render((await load('/src/pages/OverviewPage.tsx')).OverviewPage)
}

test('overview: 1 → 5 is shown as counts, never as +400%', async () => {
  const html = await overview([
    row('Murder', 1, 5),
    row('Burglary', 257, 243),
    row('Total major felonies', 2164, 2134, false),
  ])
  const card = split(cardOf(html, 'Largest increase'))
  assert.match(
    card.seen,
    /Murder 5 1 → 5 complaints \+4 complaints Small counts: percentage change omitted\./,
  )
  assert.deepEqual(card.spoken, [
    '5, up 4 from 1 a year earlier. Small counts: percentage change omitted.',
  ])
  assert.doesNotMatch(html, /400/)
  // A large base keeps its percentage
  assert.match(split(cardOf(html, 'Largest decrease')).seen, /Burglary 243 ▼ down 5\.4%/)
  assert.match(split(cardOf(html, 'Major felonies this week')).seen, /2,134 ▼ down 1\.4%/)
})

test('overview: a small comparison base shows counts first, then a labelled percentage', async () => {
  const html = await overview([row('Rape', 20, 30), row('Robbery', 242, 214)])
  assert.match(
    split(cardOf(html, 'Largest increase')).seen,
    /Rape 30 20 → 30 complaints \+10 complaints \+50%, small comparison base/,
  )
})

test('overview: no earlier total means no comparison', async () => {
  const html = await overview([row('Total major felonies', null, 2134, false)])
  assert.match(split(cardOf(html, 'Major felonies this week')).seen, /2,134 no comparison/)
})

test('only the shared helper works out a change between counts', () => {
  const files = readdirSync(`${root}src`, { recursive: true }).filter((f) => /\.tsx?$/.test(f))
  for (const file of files.filter((f) => f !== 'countChange.ts')) {
    const text = readFileSync(`${root}src/${file}`, 'utf8')
    assert.doesNotMatch(
      text,
      /change_pct(?!: number)|[\w)] \/ \(?(before|previous|\w+\.(week|d28|ytd)_prev)\b/,
      file,
    )
  }
})
