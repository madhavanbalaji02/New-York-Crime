// Phone layout regression check for the nine public pages.
//
//   node tests/browser/layout.mjs --base http://localhost:4173 [--api https://nyccrime.fyi]
//                                 [--channel chrome] [--production]
//
// For each page, at 320 and 390 px wide, in light and dark:
//   - the page never scrolls sideways: no element outside a deliberate local scroller reaches
//     past the viewport, and document/body scrollWidth <= clientWidth;
//   - every local scroller that overflows is reachable and named: a labelled region with a
//     Tab stop, or a radio group/tab list whose options take focus;
//   - the sky's scroll progress (--p) reaches 0, about 0.5 and 1 at the real scroll maximum;
//   - the top bar and the bottom tab bar keep 44x44 touch targets;
//   - no console errors (with --production, the known Cloudflare beacon error is allowed);
//   - the page never asks the chat or address lookup: such requests are blocked and counted.
//
// --api forwards the page's GET requests for /api and /rag-api to a running site, so a local
// preview build shows real data. Chat and address lookups are refused, never forwarded.
import { chromium } from 'playwright'

const args = process.argv.slice(2)
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`)
  return i === -1 ? fallback : args[i + 1]
}
const BASE = opt('base', 'http://localhost:4173').replace(/\/$/, '')
const API = opt('api', '')?.replace(/\/$/, '')
const CHANNEL = opt('channel', undefined)
const PRODUCTION = args.includes('--production')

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
  [320, 640],
  [390, 844],
]
const FORBIDDEN = /\/rag-api\/chat|geocode|address|lookup/i
const BEACON = /cloudflareinsights|static\.cloudflareinsights\.com|beacon\.min\.js/i

const browser = await chromium.launch(CHANNEL ? { channel: CHANNEL } : {})
const failures = []
let checked = 0

for (const theme of ['light', 'dark']) {
  for (const [width, height] of VIEWPORTS) {
    for (const path of PAGES) {
      const where = `${path} ${width}px ${theme}`
      const ctx = await browser.newContext({
        viewport: { width, height },
        hasTouch: true,
        isMobile: true,
      })
      await ctx.addInitScript((t) => localStorage.setItem('theme', t), theme)
      let blocked = 0
      // Registered first, so it is consulted last: anything the API route lets through.
      await ctx.route(FORBIDDEN, (route) => {
        blocked++
        return route.abort()
      })
      if (API) {
        await ctx.route(/\/(api|rag-api)\//, async (route) => {
          const url = new URL(route.request().url())
          if (route.request().method() !== 'GET' || FORBIDDEN.test(url.pathname)) {
            blocked++
            return route.abort()
          }
          const response = await route.fetch({ url: API + url.pathname + url.search })
          return route.fulfill({ response })
        })
      }
      const page = await ctx.newPage()
      const errors = []
      page.on('console', (m) => {
        if (m.type() === 'error') errors.push(m.text())
      })
      page.on('pageerror', (e) => errors.push(String(e)))

      const response = await page.goto(BASE + path, { waitUntil: 'networkidle', timeout: 60000 })
      if (!response || response.status() !== 200) {
        failures.push(`${where}: status ${response?.status()}`)
        await ctx.close()
        continue
      }
      // Let late content (charts, maps, tables) mount: walk down the page, then settle.
      await page.evaluate(async () => {
        for (let y = 0; y < document.documentElement.scrollHeight; y += 400) {
          scrollTo(0, y)
          await new Promise((r) => setTimeout(r, 60))
        }
        scrollTo(0, 0)
      })
      await page.waitForLoadState('networkidle')
      await page.waitForTimeout(800)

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
        const scrolls = (el) => ['auto', 'scroll'].includes(getComputedStyle(el).overflowX)
        const clipped = (el) => {
          for (let e = el.parentElement; e; e = e.parentElement) {
            if (['auto', 'scroll', 'hidden', 'clip'].includes(getComputedStyle(e).overflowX))
              return true
          }
          return false
        }
        const offenders = []
        const scrollers = []
        for (const el of document.body.querySelectorAll('*')) {
          if (el.closest('.sky')) continue
          const cs = getComputedStyle(el)
          if (cs.display === 'none' || cs.position === 'fixed') continue
          const r = el.getBoundingClientRect()
          if (!r.width && !r.height) continue
          if (scrolls(el) && el.scrollWidth > el.clientWidth + 1) {
            const group = ['radiogroup', 'tablist'].includes(el.getAttribute('role'))
            const named = el.getAttribute('aria-label') || el.getAttribute('aria-labelledby')
            const region = el.getAttribute('role') === 'region' && el.tabIndex === 0
            const focusable = group && el.querySelector('[tabindex="0"], button:not([tabindex])')
            scrollers.push({ el: name(el), ok: Boolean(named && (region || focusable)) })
          }
          if ((r.right > vw + 0.5 || r.left < -0.5) && !clipped(el)) {
            offenders.push(`${name(el)} [${Math.round(r.left)}, ${Math.round(r.right)}]`)
          }
        }
        scrollTo(60, 0)
        const scrollX = window.scrollX
        scrollTo(0, 0)
        return {
          vw,
          docWidth: de.scrollWidth,
          bodyWidth: document.body.scrollWidth,
          scrollX,
          offenders: offenders.slice(0, 5),
          badScrollers: scrollers.filter((s) => !s.ok).map((s) => s.el),
        }
      })
      if (layout.docWidth > layout.vw || layout.bodyWidth > layout.vw || layout.scrollX !== 0) {
        failures.push(
          `${where}: page scrolls sideways (document ${layout.docWidth}, body ${layout.bodyWidth}, viewport ${layout.vw}, scrollX ${layout.scrollX}) ${layout.offenders.join('; ')}`,
        )
      }
      if (layout.badScrollers.length) {
        failures.push(`${where}: unlabelled or unreachable scroller ${layout.badScrollers}`)
      }

      // Sky progress at the top, the middle and the real maximum.
      const progress = []
      for (const f of [0, 0.5, 1]) {
        progress.push(
          await page.evaluate(async (f) => {
            const de = document.documentElement
            scrollTo(0, Math.round((de.scrollHeight - de.clientHeight) * f))
            await new Promise((r) => setTimeout(r, 400))
            const sky = document.querySelector('.sky')
            return sky ? Number(getComputedStyle(sky).getPropertyValue('--p')) : NaN
          }, f),
        )
      }
      const [p0, pMid, p1] = progress
      if (!(p0 <= 0.01 && Math.abs(pMid - 0.5) <= 0.05 && p1 >= 0.99)) {
        failures.push(`${where}: sky progress ${progress.map((p) => p.toFixed(3)).join('/')}`)
      }

      const small = await page.evaluate(() =>
        [...document.querySelectorAll('.topbar a, .topbar button, .ptab-wrap a, .ptab-wrap button')]
          .map((e) => [e, e.getBoundingClientRect()])
          .filter(([, r]) => r.width > 0 && (r.width < 44 || r.height < 44))
          .map(
            ([e, r]) =>
              `${e.getAttribute('aria-label') || e.textContent.trim()} ${Math.round(r.width)}x${Math.round(r.height)}`,
          ),
      )
      if (small.length) failures.push(`${where}: touch targets under 44px: ${small.join(', ')}`)

      const unexpected = errors.filter((e) => !(PRODUCTION && BEACON.test(e)))
      if (unexpected.length) failures.push(`${where}: console errors: ${unexpected.join(' | ')}`)
      if (blocked) failures.push(`${where}: ${blocked} chat or address request(s) attempted`)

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
console.log(`layout check passed: ${checked} page loads, 9 pages x 2 widths x 2 themes`)
