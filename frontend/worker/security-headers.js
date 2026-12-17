// Security headers for every response the public site sends. One source of truth:
//   - worker/index.js adds API_HEADERS to /api/* and /rag-api/* responses (the Worker runs
//     for those paths only),
//   - public/_headers applies PAGE_HEADERS to the static assets (Workers Static Assets read
//     that file; it must match PAGE_HEADERS, which tests/headers.test.mjs checks),
//   - nginx-security-headers.conf applies the same to the self-hosted origin.
//
// The CSP allows scripts from 'self' only: no inline script (the theme bootstrap is
// public/theme-init.js) and no 'unsafe-eval' (Vega charts run through vega-interpreter).
// Inline *styles* are allowed: Leaflet, Recharts and Framer Motion position elements with
// style attributes. Map tiles come from tile.openstreetmap.org.

export const CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob: https://tile.openstreetmap.org",
  "font-src 'self' data:",
  "connect-src 'self'",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
  'upgrade-insecure-requests',
].join('; ')

// HSTS is raised in stages, because browsers cache it for max-age and it cannot be withdrawn
// sooner (deploy/RUNBOOK.md, "HSTS rollout"):
//   1. first release:                           max-age=86400     (1 day)
//   2. after HTTPS is verified everywhere:      max-age=604800    (1 week)
//   3. after at least one stable week:          max-age=31536000  (1 year)
// includeSubDomains is kept because every known *.nyccrime.fyi name (origin.) serves valid
// HTTPS; check any new subdomain before adding it. No `preload`: that list is hard to leave.
// The same value must appear in public/_headers and nginx-security-headers.conf (tested).
export const HSTS = 'max-age=86400; includeSubDomains'

const COMMON = {
  'Strict-Transport-Security': HSTS,
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'strict-origin-when-cross-origin',
  'Permissions-Policy':
    'camera=(), microphone=(), geolocation=(), payment=(), usb=()',
  'X-Frame-Options': 'DENY',
  'Cross-Origin-Opener-Policy': 'same-origin',
}

export const PAGE_HEADERS = { ...COMMON, 'Content-Security-Policy': CSP }

// JSON and event streams: nothing in them may run or be framed.
export const API_HEADERS = {
  ...COMMON,
  'Content-Security-Policy': "default-src 'none'; frame-ancestors 'none'",
}

export function withHeaders(response, headers) {
  const out = new Response(response.body, response)
  for (const [k, v] of Object.entries(headers)) out.headers.set(k, v)
  return out
}
