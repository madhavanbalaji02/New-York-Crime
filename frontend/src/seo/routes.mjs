// Every public route's metadata, in one place. Read by the app (document title, meta tags and
// each lazy route's loading state: src/shell/RouteMeta.tsx, src/shell/RouteFallback.tsx), by
// the build (one prerendered HTML file per route, the sitemap: scripts/prerender.mjs) and by
// the tests (tests/seo.test.mjs). Plain JavaScript so Node can read it without a build step.
//
// Wording: reported complaints, never "crimes that will happen"; no safety language
// (docs/PRODUCT_EXPERIENCE_V2.md, "Language").

export const SITE = {
  name: 'NYC Crime Intelligence',
  shortName: 'NYC Crime',
  url: 'https://nyccrime.fyi',
  image: '/og/nyc-crime.png',
  imageAlt: 'NYC Crime Intelligence: reported-crime trends, forecasts and data for New York City',
  author: 'Madhavan Balaji',
  // Not affiliated with the NYPD or the City of New York: never claim otherwise.
  disclaimer:
    'Independent project using NYC Open Data. Not affiliated with the NYPD or the City of New York.',
}

/**
 * @typedef {object} RouteMeta
 * @property {string} path          the canonical path
 * @property {string} title         the document title (unique)
 * @property {string} description   the meta description (unique)
 * @property {string} eyebrow       the small label above the page heading
 * @property {string} h1            the page heading
 * @property {string} intro         one sentence under the heading
 * @property {string} crumb         the page's name in breadcrumbs
 * @property {boolean} [dataset]    also describe the underlying data as a schema.org Dataset
 */

/** @type {RouteMeta[]} */
export const ROUTES = [
  {
    path: '/',
    title: 'NYC Crime Intelligence: Trends, Forecasts and Data',
    description:
      'Explore NYPD reported-complaint trends since 2006, current weekly CompStat statistics and transparent forecasts with likely ranges, with the data behind every result.',
    eyebrow: 'NYC Crime Intelligence',
    h1: 'Understand reported crime across New York City.',
    intro:
      'Explore NYPD complaint trends since 2006, current weekly statistics and transparent forecasts—with the data behind every result.',
    crumb: 'Overview',
    dataset: true,
  },
  {
    path: '/forecasts',
    title: 'NYC Crime Forecasts with Uncertainty | NYC Crime',
    description:
      'Daily forecasts of reported-complaint volume for every NYC neighborhood, precinct and council district, with daily ranges that target 80% coverage, the data cutoff and evaluation against baselines.',
    eyebrow: 'Forecasts',
    h1: 'Forecasts of reported complaint counts, area by area.',
    intro:
      'Forecasts of reported complaint counts for the coming days in every neighborhood, precinct and council district. Daily ranges target 80% coverage in historical evaluation. Coverage has not yet been established for every longer horizon currently displayed.',
    crumb: 'Forecasts',
    dataset: true,
  },
  {
    path: '/analytics',
    title: 'Explore NYC Reported Crime by Time, Type and Arrests | NYC Crime',
    description:
      'When NYPD complaints are reported across the week, how arrests compare with reported complaints by type, and victim and suspect attributes as recorded.',
    eyebrow: 'Explore',
    h1: 'When and what is reported.',
    intro:
      'Reported complaints by hour and weekday, arrests compared with complaints of the same type, and victim and suspect attributes as the NYPD recorded them.',
    crumb: 'Explore',
    dataset: true,
  },
  {
    path: '/area',
    title: 'Reported Crime by NYC Address or Neighborhood | NYC Crime',
    description:
      'Look up a New York City address to see reported complaints in its neighborhood over the last year, per 100,000 residents, compared with its borough and the city.',
    eyebrow: 'Places',
    h1: 'Reported crime in your neighborhood.',
    intro:
      'Look up a New York City address to see its neighborhood’s reported complaints over the last year, compared with its borough and the city.',
    crumb: 'Places',
  },
  {
    path: '/chat',
    title: 'Ask NYC Crime Data | Evidence-Checked Answers',
    description:
      'Ask questions about reported crime in New York City since 2006. Answers are checked against the returned data and show their supporting figures and query.',
    eyebrow: 'Ask',
    h1: 'Ask NYC crime data.',
    intro:
      'Ask about reported crime in New York City since 2006, or about the forecasts. Each answer shows the data and query behind it.',
    crumb: 'Ask',
  },
  {
    path: '/subway',
    title: 'NYC Subway Crime per Million Riders',
    description:
      'Reported complaints in the NYC subway per million riders, station by station: NYPD complaints matched to the nearest station and MTA ridership.',
    eyebrow: 'Subway',
    h1: 'Reported complaints per million riders.',
    intro:
      'Complaints reported in the subway per million riders, by station: NYPD complaints matched to the nearest station, with MTA ridership from turnstile and OMNY counts.',
    crumb: 'Subway',
  },
  {
    path: '/shootings',
    title: 'NYC Recorded Shooting Incidents since 2006 | NYC Crime',
    description:
      'Every NYPD-recorded shooting incident in New York City since 2006: yearly totals, time of day, and neighborhoods with the highest recorded rates per 100,000 residents.',
    eyebrow: 'Shooting incidents',
    h1: 'Recorded shooting incidents since 2006.',
    intro:
      'Every NYPD-recorded shooting incident since 2006, from its own dataset: by year, by hour and by neighborhood.',
    crumb: 'Shootings',
  },
  {
    path: '/architecture',
    title: 'How NYC Crime Intelligence Works: Data Pipeline and Stack',
    description:
      'How NYC complaint records travel from the city’s open-data portal through the pipeline, models and checks to this site, and the tools used along the way.',
    eyebrow: 'Architecture',
    h1: 'From open data to this page.',
    intro:
      'How crime records travel from the city’s data portal to this website, and the tools used along the way.',
    crumb: 'Architecture',
  },
  {
    path: '/case-study',
    title: 'Case Study: Methods, Model Evaluation and Responsible Use | NYC Crime',
    description:
      'How NYC Crime Intelligence was built: semantic analytics, evidence-checked answers, an immutable forecast ledger, evaluation against baselines and responsible-use limits.',
    eyebrow: 'Case study',
    h1: 'How it was built, and how well it works.',
    intro:
      'A full-stack crime analytics platform for New York City: data pipeline, forecasting models, API, evidence-checked assistant, website and deployment.',
    crumb: 'About',
  },
]

// Old addresses that still work: they redirect permanently (public/_redirects, nginx-site.conf,
// and the client router).
export const REDIRECTS = [{ from: '/forecast', to: '/forecasts' }]

export const NOT_FOUND = {
  title: 'Page not found | NYC Crime',
  description: 'This page does not exist on NYC Crime Intelligence.',
}

/** @param {string} pathname */
export function routeFor(pathname) {
  const clean = pathname.length > 1 ? pathname.replace(/\/+$/, '') : pathname
  return ROUTES.find((r) => r.path === clean) ?? null
}

/** The canonical URL: the route's own path, never its query string or fragment. */
export function canonicalUrl(path) {
  return SITE.url + (path === '/' ? '/' : path)
}

/** A known route's metadata, for the page that renders it. Throws on a typo. */
export function pageMeta(path) {
  const route = routeFor(path)
  if (!route) throw new Error(`No route metadata for ${path}`)
  return route
}
