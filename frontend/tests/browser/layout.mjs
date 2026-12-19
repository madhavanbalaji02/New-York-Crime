// Layout regression check for the nine public pages, against a local build only.
//
//   node tests/browser/layout.mjs --base http://127.0.0.1:8088 [--compare http://127.0.0.1:8089]
//                                 [--channel chrome]
//
// --base serves the build under test (CI: this PR's nginx image). --compare, if given, serves
// the base branch's build; tablet and desktop geometry must then match it.
//
// Nothing leaves the machine. Every request is routed:
//   - the local server's own files load normally;
//   - GET /api/* and /rag-api/* are answered from tests/browser/fixtures/api.json;
//   - map tiles are answered with a blank image;
//   - chat messages, address searches, any other API call and any other host are refused, and
//     fail the run.
//
// For each page, at 320, 390, 768 and 1440 px, in light and dark:
//   - the page never scrolls sideways (document and body width, scrollX), and no global
//     overflow-x: hidden/clip on html, body, #root, .route or main;
//   - every ScrollRegion ([data-scroll-region]) is a named region with a Tab stop when, and
//     only when, it overflows; a wide one still scrolls sideways, also with the arrow keys;
//   - any other local scroller is a radio group or tab list whose options take focus;
//   - the sky's scroll progress (--p) reaches 0, about 0.5 and 1 at the real scroll maximum;
//   - phones keep 44x44 px targets in the top bar and the tab bar;
//   - no console errors or uncaught exceptions;
//   - with --compare, at 768 and 1440 px: the same boxes for the page's sections, cards,
//     filters, tables and heatmap as the base build (within 1 px).
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright'

const args = process.argv.slice(2)
const opt = (name) => {
  const i = args.indexOf(`--${name}`)
  return i === -1 ? undefined : args[i + 1]
}
const BASE = (opt('base') ?? 'http://127.0.0.1:8088').replace(/\/$/, '')
const COMPARE = opt('compare')?.replace(/\/$/, '')
const CHANNEL = opt('channel')

const FIXTURES = JSON.parse(
  readFileSync(new URL('./fixtures/api.json', import.meta.url), 'utf8'),
).responses
const PAGES = [
  '/',
  '/forecasts',
  '/area',
  '/analytics',
  '/shootings',
  '/subway',
  '/architecture',
  '/case-study',
  '/chat',
]
const VIEWPORTS = [
  { width: 320, height: 640, phone: true },
  { width: 390, height: 844, phone: true },
  { width: 768, height: 1024, phone: false },
  { width: 1440, height: 900, phone: false },
]
const FORBIDDEN = /\/rag-api\/chat|geocode|address|lookup|search/i
const TILE_HOST = 'tile.openstreetmap.org'
// A 1x1 transparent PNG.
const BLANK_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==',
  'base64',
)
const GEOMETRY = [
  'main#main > *',
  'main#main section.card',
  '.filters',
  '.case-decisions',
  '.heatmap-scroll',
  '.table-scroll',
  '.topbar',
  'footer',
]

function fixtureFor(url) {
  const key = url.pathname + url.search
  if (FIXTURES[key]) return FIXTURES[key]
  const samePath = Object.keys(FIXTURES).find((k) => k.split('?')[0] === url.pathname)
  return samePath ? FIXTURES[samePath] : null
}

const browser = await chromium.launch(CHANNEL ? { channel: CHANNEL } : {})
const failures = []
let checked = 0

async function open(origin, path, viewport, theme) {
  const ctx = await browser.newContext({
    viewport: { width: viewport.width, height: viewport.height },
    isMobile: viewport.phone,
    hasTouch: viewport.phone,
    reducedMotion: 'reduce',
  })
  await ctx.addInitScript((t) => localStorage.setItem('theme', t), theme)
  const refused = []
  const own = new URL(origin).origin
  await ctx.route('**/*', async (route) => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.origin === own) {
      if (!/^\/(api|rag-api)\//.test(url.pathname)) return route.continue()
      if (req.method() !== 'GET' || FORBIDDEN.test(url.pathname)) {
        refused.push(`${req.method()} ${url.pathname}`)
        return route.abort()
      }
      const fixture = fixtureFor(url)
      if (!fixture) {
        refused.push(`no fixture for ${url.pathname}${url.search}`)
        return route.fulfill({ status: 404, json: { detail: 'no fixture' } })
      }
      return route.fulfill({ status: fixture.status, json: fixture.body })
    }
    if (url.host === TILE_HOST) {
      return route.fulfill({ status: 200, contentType: 'image/png', body: BLANK_PNG })
    }
    refused.push(`external ${url.host}`)
    return route.abort()
  })
  const page = await ctx.newPage()
  const errors = []
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()))
  page.on('pageerror', (e) => errors.push(String(e)))
  const response = await page.goto(origin + path, { waitUntil: 'networkidle', timeout: 60000 })
  // Let late content (charts, maps, tables) mount, open every "Show as table", settle.
  await page.evaluate(async () => {
    for (let y = 0; y < document.documentElement.scrollHeight; y += 400) {
      scrollTo(0, y)
      await new Promise((r) => setTimeout(r, 50))
    }
    for (const d of document.querySelectorAll('details')) d.open = true
    scrollTo(0, 0)
  })
  await page.waitForLoadState('networkidle')
  await page.waitForTimeout(700)
  return { ctx, page, response, errors, refused }
}

const geometry = (page) =>
  page.evaluate((selectors) => {
    const boxes = {}
    for (const sel of selectors) {
      document.querySelectorAll(sel).forEach((el, i) => {
        const r = el.getBoundingClientRect()
        if (!r.width && !r.height) return
        boxes[`${sel}[${i}]`] = [r.left, r.top + scrollY, r.width, r.height].map(Math.round)
      })
    }
    return boxes
  }, GEOMETRY)

for (const theme of ['light', 'dark']) {
  for (const viewport of VIEWPORTS) {
    for (const path of PAGES) {
      const where = `${path} ${viewport.width}px ${theme}`
      const fail = (msg) => failures.push(`${where}: ${msg}`)
      const { ctx, page, response, errors, refused } = await open(BASE, path, viewport, theme)
      if (!response || response.status() !== 200) {
        fail(`status ${response?.status()}`)
        await ctx.close()
        continue
      }

      const layout = await page.evaluate(() => {
        const de = document.documentElement
        const vw = de.clientWidth
        const name = (el) => {
          const parts = []
          for (let e = el, i = 0; e && e.nodeType === 1 && i < 3; i++, e = e.parentElement) {
            const cls = [...e.classList].slice(0, 2).join('.')
            parts.unshift(e.tagName.toLowerCase() + (cls ? `.${cls}` : ''))
          }
          return parts.join(' > ')
        }
        const scrollable = (el) => ['auto', 'scroll'].includes(getComputedStyle(el).overflowX)
        const clipped = (el) => {
          for (let e = el.parentElement; e; e = e.parentElement) {
            if (['auto', 'scroll', 'hidden', 'clip'].includes(getComputedStyle(e).overflowX))
              return true
          }
          return false
        }
        const offenders = []
        const otherScrollers = []
        for (const el of document.body.querySelectorAll('*')) {
          if (el.closest('.sky')) continue
          const cs = getComputedStyle(el)
          if (cs.display === 'none' || cs.position === 'fixed') continue
          const r = el.getBoundingClientRect()
          if (!r.width && !r.height) continue
          if (
            !el.hasAttribute('data-scroll-region') &&
            scrollable(el) &&
            el.scrollWidth > el.clientWidth + 1
          ) {
            const group = ['radiogroup', 'tablist'].includes(el.getAttribute('role'))
            const named = el.getAttribute('aria-label') || el.getAttribute('aria-labelledby')
            if (!(group && named && el.querySelector('[tabindex="0"], button:not([tabindex])')))
              otherScrollers.push(name(el))
          }
          if ((r.right > vw + 0.5 || r.left < -0.5) && !clipped(el)) {
            offenders.push(`${name(el)} [${Math.round(r.left)}, ${Math.round(r.right)}]`)
          }
        }
        const regions = [...document.querySelectorAll('[data-scroll-region]')]
          .filter((el) => el.getBoundingClientRect().width > 0)
          .map((el) => {
            const wide = el.scrollWidth > el.clientWidth + 1
            const overflows = wide || el.scrollHeight > el.clientHeight + 1
            let scrollsSideways = null
            if (wide) {
              el.scrollLeft = 40
              scrollsSideways = el.scrollLeft > 0
              el.scrollLeft = 0
            }
            return {
              el: name(el),
              overflows,
              wide,
              scrollsSideways,
              role: el.getAttribute('role'),
              label: el.getAttribute('aria-label'),
              tabindex: el.getAttribute('tabindex'),
            }
          })
        const globalHidden = ['html', 'body', '#root', '.route', 'main']
          .map((s) => document.querySelector(s))
          .filter(Boolean)
          .filter((el) => ['hidden', 'clip'].includes(getComputedStyle(el).overflowX))
          .map(name)
        scrollTo(60, 0)
        const scrollX = window.scrollX
        scrollTo(0, 0)
        return {
          vw,
          docWidth: de.scrollWidth,
          bodyWidth: document.body.scrollWidth,
          scrollX,
          offenders: offenders.slice(0, 5),
          otherScrollers,
          regions,
          globalHidden,
        }
      })
      if (layout.docWidth > layout.vw || layout.bodyWidth > layout.vw || layout.scrollX !== 0) {
        fail(
          `page scrolls sideways (document ${layout.docWidth}, body ${layout.bodyWidth}, viewport ${layout.vw}, scrollX ${layout.scrollX}) ${layout.offenders.join('; ')}`,
        )
      }
      if (layout.globalHidden.length) fail(`global overflow-x hidden on ${layout.globalHidden}`)
      if (layout.otherScrollers.length) fail(`unnamed local scroller ${layout.otherScrollers}`)
      for (const r of layout.regions) {
        if (r.overflows && !(r.role === 'region' && r.label && r.tabindex === '0')) {
          fail(`overflowing ScrollRegion is not a named, focusable region: ${JSON.stringify(r)}`)
        }
        if (!r.overflows && (r.tabindex !== null || r.role !== null)) {
          fail(`ScrollRegion that fits adds a Tab stop or role: ${JSON.stringify(r)}`)
        }
        if (r.wide && !r.scrollsSideways) fail(`wide ScrollRegion does not scroll: ${r.el}`)
      }
      // The keyboard scrolls a wide region once it has focus.
      const wide = page.locator('[data-scroll-region][tabindex="0"]').filter({
        has: page.locator('*'),
      })
      for (let i = 0; i < (await wide.count()); i++) {
        const region = wide.nth(i)
        if (!(await region.evaluate((el) => el.scrollWidth > el.clientWidth + 1))) continue
        await region.scrollIntoViewIfNeeded()
        await region.focus()
        for (let k = 0; k < 4; k++) await page.keyboard.press('ArrowRight')
        await page.waitForTimeout(150)
        const left = await region.evaluate((el) => el.scrollLeft)
        if (!(left > 0)) fail(`arrow keys do not scroll ${await region.getAttribute('aria-label')}`)
        await region.evaluate((el) => (el.scrollLeft = 0))
        break
      }

      const progress = []
      for (const f of [0, 0.5, 1]) {
        progress.push(
          await page.evaluate(async (f) => {
            const de = document.documentElement
            scrollTo(0, Math.round((de.scrollHeight - de.clientHeight) * f))
            await new Promise((r) => setTimeout(r, 350))
            const sky = document.querySelector('.sky')
            return sky ? Number(getComputedStyle(sky).getPropertyValue('--p')) : NaN
          }, f),
        )
      }
      const [p0, pMid, p1] = progress
      if (!(p0 <= 0.01 && Math.abs(pMid - 0.5) <= 0.05 && p1 >= 0.999)) {
        fail(`sky progress ${progress.map((p) => p.toFixed(3)).join('/')}`)
      }

      if (viewport.phone) {
        const small = await page.evaluate(() =>
          [
            ...document.querySelectorAll(
              '.topbar a, .topbar button, .ptab-wrap a, .ptab-wrap button',
            ),
          ]
            .map((e) => [e, e.getBoundingClientRect()])
            .filter(([, r]) => r.width > 0 && (r.width < 44 || r.height < 44))
            .map(
              ([e, r]) =>
                `${e.getAttribute('aria-label') || e.textContent.trim()} ${Math.round(r.width)}x${Math.round(r.height)}`,
            ),
        )
        if (small.length) fail(`touch targets under 44px: ${small.join(', ')}`)
      }

      if (COMPARE && !viewport.phone) {
        await page.evaluate(() => scrollTo(0, 0))
        const head = await geometry(page)
        const other = await open(COMPARE, path, viewport, theme)
        const base = await geometry(other.page)
        await other.ctx.close()
        const keys = new Set([...Object.keys(head), ...Object.keys(base)])
        const diffs = [...keys].filter(
          (k) => !head[k] || !base[k] || head[k].some((v, i) => Math.abs(v - base[k][i]) > 1),
        )
        if (diffs.length) {
          fail(
            `layout differs from the base build: ${diffs
              .slice(0, 4)
              .map((k) => `${k} ${JSON.stringify(base[k])} -> ${JSON.stringify(head[k])}`)
              .join('; ')}`,
          )
        }
      }

      if (errors.length) fail(`console errors: ${errors.join(' | ')}`)
      if (refused.length) fail(`refused requests: ${[...new Set(refused)].join(', ')}`)
      checked++
      await ctx.close()
    }
  }
}

await browser.close()
if (failures.length) {
  console.error(failures.join('\n'))
  console.error(`layout check: ${failures.length} problem(s) in ${checked} page loads`)
  process.exit(1)
}
console.log(
  `layout check passed: ${checked} page loads (9 pages x 4 widths x 2 themes)${COMPARE ? ', tablet and desktop geometry match the base build' : ''}`,
)
