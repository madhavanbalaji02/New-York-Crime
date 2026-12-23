// Build step (vite.config.ts, after the bundle is written): one HTML file per public route,
// each with its own title, description, canonical URL, Open Graph and Twitter tags, JSON-LD
// and the route's heading and introduction as plain HTML, so search engines and link
// previews see them without running JavaScript. React replaces the static markup when it
// renders (createRoot, not hydration), so the two never have to match exactly.
//
// Files are written as dist/<route>.html (dist/index.html for /): Cloudflare Workers Static
// Assets serves /forecasts from forecasts.html without a redirect, and nginx does the same
// with try_files $uri $uri.html (nginx-site.conf). Also writes sitemap.xml.
//
// JSON-LD goes in <script type="application/ld+json">: a data block the browser never runs,
// so the CSP (script-src 'self', no inline scripts) is unchanged. tests/seo.test.mjs checks
// that no other inline script appears.

import { NOT_FOUND, ROUTES, SITE, canonicalUrl } from '../src/seo/routes.mjs'

const esc = (s) =>
  String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')

// JSON inside a script element: "</" must not close it.
const jsonLd = (data) => JSON.stringify(data).replace(/</g, '\\u003c')

export function structuredData(route) {
  const url = canonicalUrl(route.path)
  const graph = [
    {
      '@type': 'WebSite',
      '@id': `${SITE.url}/#website`,
      name: SITE.name,
      url: `${SITE.url}/`,
      inLanguage: 'en-US',
      publisher: { '@type': 'Person', name: SITE.author },
    },
    {
      '@type': 'WebPage',
      '@id': `${url}#webpage`,
      url,
      name: route.title,
      description: route.description,
      isPartOf: { '@id': `${SITE.url}/#website` },
      inLanguage: 'en-US',
    },
    {
      '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Overview', item: `${SITE.url}/` },
        ...(route.path === '/'
          ? []
          : [{ '@type': 'ListItem', position: 2, name: route.crumb, item: url }]),
      ],
    },
  ]
  if (route.dataset) {
    graph.push({
      '@type': 'Dataset',
      name: 'New York City reported crime complaints, aggregated',
      description:
        'Aggregate NYPD complaint counts since 2006 by area and day, weekly CompStat figures and model forecasts of reported-complaint volume, with likely ranges for single areas (citywide values are experimental point forecasts). Derived from NYC Open Data; independent and not affiliated with the NYPD or the City of New York.',
      url,
      isAccessibleForFree: true,
      creator: { '@type': 'Person', name: SITE.author },
      isBasedOn: 'https://opendata.cityofnewyork.us/',
      spatialCoverage: { '@type': 'Place', name: 'New York City, NY, USA' },
      temporalCoverage: '2006-01-01/..',
      keywords: ['NYC', 'NYPD complaints', 'reported crime', 'forecast', 'open data'],
    })
  }
  return { '@context': 'https://schema.org', '@graph': graph }
}

export function headTags(route) {
  const url = canonicalUrl(route.path)
  const image = SITE.url + SITE.image
  return [
    `<title>${esc(route.title)}</title>`,
    `<meta name="description" content="${esc(route.description)}" />`,
    `<link rel="canonical" href="${esc(url)}" />`,
    `<meta property="og:type" content="website" />`,
    `<meta property="og:site_name" content="${esc(SITE.name)}" />`,
    `<meta property="og:title" content="${esc(route.title)}" />`,
    `<meta property="og:description" content="${esc(route.description)}" />`,
    `<meta property="og:url" content="${esc(url)}" />`,
    `<meta property="og:image" content="${esc(image)}" />`,
    `<meta property="og:image:alt" content="${esc(SITE.imageAlt)}" />`,
    `<meta name="twitter:card" content="summary_large_image" />`,
    `<meta name="twitter:title" content="${esc(route.title)}" />`,
    `<meta name="twitter:description" content="${esc(route.description)}" />`,
    `<meta name="twitter:image" content="${esc(image)}" />`,
    `<script type="application/ld+json">${jsonLd(structuredData(route))}</script>`,
  ].join('\n    ')
}

// What a visitor (or crawler) sees before the JavaScript runs: the navigation as plain links
// and the route's heading. Same class names as the app, so the styles already apply.
export function staticBody(route) {
  const links = ROUTES.map((r) => `<a href="${esc(r.path)}">${esc(r.crumb)}</a>`).join(' ')
  return [
    `<div class="static-shell">`,
    `<header class="topbar"><a class="brand" href="/">${esc(SITE.shortName)}</a><nav aria-label="Pages" class="static-nav">${links}</nav></header>`,
    `<main class="page" id="main"><header class="page-header${route.path === '/' ? ' page-header-hero' : ''}">`,
    `<p class="eyebrow">${esc(route.eyebrow)}</p>`,
    `<h1><span>${esc(route.h1)}</span></h1>`,
    `<p>${esc(route.intro)}</p>`,
    `</header>`,
    `<noscript><p class="status">This page needs JavaScript for its charts and data. ${esc(SITE.disclaimer)}</p></noscript>`,
    `</main></div>`,
  ].join('')
}

const TITLE_RE = /<title>[^<]*<\/title>/

export function renderRoute(template, route) {
  if (!TITLE_RE.test(template) || !template.includes('<div id="root"></div>')) {
    throw new Error('prerender: index.html has no <title> or empty #root to fill')
  }
  return template
    .replace(TITLE_RE, headTags(route))
    .replace('<div id="root"></div>', `<div id="root">${staticBody(route)}</div>`)
}

// Unknown paths fall back to the app's index.html (the SPA), whose own page says "not found"
// and marks itself noindex (src/shell/RouteMeta.tsx).
export function notFoundMeta() {
  return NOT_FOUND
}

export function fileFor(path) {
  return path === '/' ? 'index.html' : `${path.slice(1)}.html`
}

export function sitemap() {
  const urls = ROUTES.map((r) => `  <url><loc>${esc(canonicalUrl(r.path))}</loc></url>`).join('\n')
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`
}

// Writes the files into a built dist directory.
export async function prerender(distDir) {
  const { readFile, writeFile } = await import('node:fs/promises')
  const { join } = await import('node:path')
  const template = await readFile(join(distDir, 'index.html'), 'utf8')
  for (const route of ROUTES) {
    await writeFile(join(distDir, fileFor(route.path)), renderRoute(template, route))
  }
  await writeFile(join(distDir, 'sitemap.xml'), sitemap())
}
