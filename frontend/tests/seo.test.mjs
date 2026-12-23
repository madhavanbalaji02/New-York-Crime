// Search and sharing: every public route has its own title, description, canonical URL and
// social tags in its first HTML; robots.txt and sitemap.xml are real files; old addresses
// redirect; the prerendered HTML adds no script the CSP would block; and the product's wording
// stays within the approved language (docs/PRODUCT_EXPERIENCE_V2.md).
import assert from 'node:assert/strict'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { fileFor, renderRoute, sitemap, structuredData } from '../scripts/prerender.mjs'
import { NOT_FOUND, REDIRECTS, ROUTES, SITE, canonicalUrl, routeFor } from '../src/seo/routes.mjs'

const root = fileURLToPath(new URL('..', import.meta.url))
const read = (p) => readFileSync(join(root, p), 'utf8')
const template = read('index.html')

const PUBLIC_ROUTES = [
  '/',
  '/forecasts',
  '/analytics',
  '/area',
  '/chat',
  '/subway',
  '/shootings',
  '/architecture',
  '/case-study',
]

const metaContent = (html, attr, key) =>
  html.match(new RegExp(`<meta ${attr}="${key}" content="([^"]*)"`))?.[1]

test('every public route has metadata, and no others are listed', () => {
  assert.deepEqual(ROUTES.map((r) => r.path).sort(), [...PUBLIC_ROUTES].sort())
})

test('titles and descriptions are unique and a sensible length', () => {
  const titles = new Set(ROUTES.map((r) => r.title))
  const descriptions = new Set(ROUTES.map((r) => r.description))
  assert.equal(titles.size, ROUTES.length)
  assert.equal(descriptions.size, ROUTES.length)
  for (const r of ROUTES) {
    assert.ok(
      r.title.length >= 20 && r.title.length <= 75,
      `${r.path} title length ${r.title.length}`,
    )
    assert.ok(
      r.description.length >= 70 && r.description.length <= 200,
      `${r.path} description length ${r.description.length}`,
    )
  }
  assert.equal(routeFor('/').title, 'NYC Crime Intelligence: Trends, Forecasts and Data')
  assert.equal(routeFor('/forecasts').title, 'NYC Crime Forecasts with Uncertainty | NYC Crime')
  assert.equal(routeFor('/chat').title, 'Ask NYC Crime Data | Evidence-Checked Answers')
  assert.equal(routeFor('/subway').title, 'NYC Subway Crime per Million Riders')
})

test('canonical URLs are the base route on the production host', () => {
  assert.equal(canonicalUrl('/'), 'https://nyccrime.fyi/')
  assert.equal(canonicalUrl('/forecasts'), 'https://nyccrime.fyi/forecasts')
  // Trailing slashes resolve to the same route; query strings never reach the canonical.
  assert.equal(routeFor('/forecasts/').path, '/forecasts')
  assert.equal(routeFor('/forecast'), null)
  for (const r of ROUTES) assert.doesNotMatch(canonicalUrl(r.path), /[?#]/)
})

test('each prerendered page carries its own head and heading', () => {
  for (const r of ROUTES) {
    const html = renderRoute(template, r)
    assert.equal((html.match(/<title>/g) ?? []).length, 1, r.path)
    assert.ok(html.includes(`<title>${r.title.replace(/&/g, '&amp;')}</title>`), r.path)
    assert.equal(metaContent(html, 'name', 'description'), r.description.replace(/&/g, '&amp;'))
    assert.ok(html.includes(`<link rel="canonical" href="${canonicalUrl(r.path)}" />`), r.path)
    assert.equal(metaContent(html, 'property', 'og:url'), canonicalUrl(r.path))
    assert.equal(metaContent(html, 'property', 'og:image'), SITE.url + SITE.image)
    assert.equal(metaContent(html, 'name', 'twitter:card'), 'summary_large_image')
    assert.ok(html.includes(`<h1><span>${r.h1.replace(/&/g, '&amp;')}</span></h1>`), r.path)
    // Indexable: no noindex on a real route
    assert.doesNotMatch(html, /noindex/)
  }
})

test('prerendered HTML adds no inline script but JSON-LD data', () => {
  for (const r of ROUTES) {
    const html = renderRoute(template, r)
    const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)]
    for (const [, attrs, body] of scripts) {
      if (/\bsrc=/.test(attrs)) continue
      assert.match(attrs, /type="application\/ld\+json"/, `${r.path}: inline script ${attrs}`)
      JSON.parse(body) // a data block, never code
      assert.doesNotMatch(body, /<\/script/i)
    }
    assert.doesNotMatch(html, /\son[a-z]+="/i, `${r.path}: inline event handler`)
  }
})

test('structured data: WebSite, WebPage and breadcrumbs, a Dataset where declared, no affiliation claim', () => {
  for (const r of ROUTES) {
    const types = structuredData(r)['@graph'].map((n) => n['@type'])
    assert.ok(
      types.includes('WebSite') && types.includes('WebPage') && types.includes('BreadcrumbList'),
    )
    assert.equal(types.includes('Dataset'), Boolean(r.dataset), r.path)
    if (r.path === '/') assert.ok(types.includes('Dataset'))
    const text = JSON.stringify(structuredData(r))
    assert.doesNotMatch(text, /"(publisher|creator|provider)":\{[^}]*(NYPD|City of New York)/)
  }
})

test('robots.txt allows crawling and names the sitemap', () => {
  assert.equal(
    read('public/robots.txt'),
    'User-agent: *\nAllow: /\n\nSitemap: https://nyccrime.fyi/sitemap.xml\n',
  )
})

test('sitemap.xml lists every public route once, by canonical URL', () => {
  const xml = sitemap()
  assert.match(
    xml,
    /^<\?xml version="1.0" encoding="UTF-8"\?>\n<urlset xmlns="http:\/\/www.sitemaps.org\/schemas\/sitemap\/0.9">/,
  )
  const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1])
  assert.deepEqual(locs.sort(), PUBLIC_ROUTES.map(canonicalUrl).sort())
  assert.doesNotMatch(xml, /<html|<div/)
})

test('route files are where Cloudflare and nginx look for them', () => {
  assert.equal(fileFor('/'), 'index.html')
  assert.equal(fileFor('/forecasts'), 'forecasts.html')
  assert.equal(fileFor('/case-study'), 'case-study.html')
  // nginx tries $uri.html before falling back to the app
  assert.match(read('nginx-site.conf'), /try_files \$uri \$uri\.html \$uri\/ \/index\.html;/)
})

test('old addresses redirect permanently, everywhere the site is served', () => {
  assert.deepEqual(REDIRECTS, [{ from: '/forecast', to: '/forecasts' }])
  const cf = read('public/_redirects')
    .split('\n')
    .filter((l) => l && !l.startsWith('#'))
  assert.deepEqual(cf, ['/forecast /forecasts 301'])
  assert.match(
    read('nginx-site.conf'),
    /location = \/forecast \{\s*absolute_redirect off;\s*return 301 \/forecasts;\s*\}/,
  )
  assert.match(
    read('src/App.tsx'),
    /<Route path="\/forecast" element=\{<Navigate to="\/forecasts" replace \/>\} \/>/,
  )
  // No loop: the target is a real route that redirects nowhere.
  for (const { from, to } of REDIRECTS) {
    assert.ok(routeFor(to), to)
    assert.ok(!REDIRECTS.some((r) => r.from === to), `${from} -> ${to} loops`)
  }
})

test('unknown pages are noindex and chat transcripts are never in a URL', () => {
  assert.match(NOT_FOUND.title, /not found/i)
  const meta = read('src/shell/RouteMeta.tsx')
  assert.match(meta, /setMeta\('name', 'robots', 'noindex'\)/)
  // The overview hands a question to the chat in router state, never the address bar.
  const overview = read('src/pages/OverviewPage.tsx')
  assert.match(overview, /navigate\('\/chat', \{ state: \{ draft: q \} \}\)/)
  assert.doesNotMatch(overview, /\/chat\?/)
})

test(
  'the built site, when present, matches what the tests render',
  { skip: !existsSync(join(root, 'dist/index.html')) },
  () => {
    for (const r of ROUTES) {
      const html = readFileSync(join(root, 'dist', fileFor(r.path)), 'utf8')
      assert.ok(html.includes(`<link rel="canonical" href="${canonicalUrl(r.path)}" />`), r.path)
      const inline = [...html.matchAll(/<script\b([^>]*)>/g)].filter(([, a]) => !/\bsrc=/.test(a))
      for (const [, attrs] of inline) assert.match(attrs, /application\/ld\+json/)
    }
    assert.equal(readFileSync(join(root, 'dist/robots.txt'), 'utf8'), read('public/robots.txt'))
    assert.equal(readFileSync(join(root, 'dist/sitemap.xml'), 'utf8'), sitemap())
  },
)

// ---- Language -----------------------------------------------------------------------------

function sources(dir) {
  return readdirSync(join(root, dir)).flatMap((name) => {
    const p = join(dir, name)
    if (statSync(join(root, p)).isDirectory()) return sources(p)
    return /\.(tsx?|mjs)$/.test(name) ? [p] : []
  })
}

// Visible text only, roughly: string literals and JSX text, without comments.
const visible = (code) =>
  code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:'"`])\/\/.*$/gm, '$1')

const FORBIDDEN = [
  /\bsafest\b/i,
  /\bsafe(r)? (neighbou?rhood|area|place|street|block)/i,
  /\bdangerous\b/i,
  /crime will happen/i,
  /chance of being a victim/i,
  /police should patrol/i,
  /\bhotspots?\b/i,
  /predict who will commit/i,
  /hardest[- ]hit/i,
  /\bAI knows\b/i,
  /\breal[- ]time\b/i,
  /safety score/i,
  /predicted crimes/i,
  /crime around your block/i,
  /ask the data anything/i,
  /who is affected/i,
]

// The responsible-use section states, in the negative, what the site does not do. Those
// sentences are the point, so they are allowed there and only there.
const ALLOWED = [
  { file: 'src/pages/CaseStudyPage.tsx', pattern: /predict who will commit/i },
  { file: 'src/pages/CaseStudyPage.tsx', pattern: /\bhotspots?\b/i },
]

test('forbidden wording does not appear in the product', () => {
  const files = [...sources('src'), 'scripts/prerender.mjs', 'index.html']
  const hits = []
  for (const f of files) {
    const text = visible(read(f))
    for (const pattern of FORBIDDEN) {
      if (ALLOWED.some((a) => a.file === f && String(a.pattern) === String(pattern))) continue
      // The deprecated API field's name (safety_score) is code, not wording.
      const match = text.replace(/safety_score/g, '').match(pattern)
      if (match) hits.push(`${f}: "${match[0]}"`)
    }
  }
  assert.deepEqual(hits, [])
})

test('forecasts are described as reported complaints', () => {
  for (const f of [
    'src/components/ForecastStrip.tsx',
    'src/components/CrimeMap.tsx',
    'src/pages/OverviewPage.tsx',
  ]) {
    assert.match(read(f), /reported complaint|forecast complaints/i, f)
  }
  assert.match(
    read('src/pages/OverviewPage.tsx'),
    /Daily ranges target 80% coverage in historical evaluation\. Coverage has not yet been established for every longer horizon currently displayed\./,
  )
})

test('the responsible-use limitations are still on the case study', () => {
  const page = read('src/pages/CaseStudyPage.tsx')
  assert.match(page, /id="responsible-use"/)
  assert.match(page, /Reported is not the same as happened/)
  assert.match(page, /Acknowledgements and inspiration/)
  assert.doesNotMatch(page, /rebuilt on NYPD data|follows that project/)
})
