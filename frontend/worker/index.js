// The public site on Cloudflare (deploy/cloudflare.md). Workers static assets serve the React
// build (wrangler.jsonc). This code runs for /api/* and /rag-api/*, which it forwards through
// the Cloudflare Tunnel to the Docker stack (same origin for the browser, so the app needs no
// API URL and no CORS), and for paths that match no file (see staticFallback).
//
// env.ORIGIN_URL     the tunnel's hostname, e.g. https://origin.example.com (a wrangler var)
// env.ORIGIN_SECRET  shared with the frontend container; nginx refuses requests without it

import { API_HEADERS, withHeaders } from './security-headers.js'

const PROXIED = ['/api/', '/rag-api/']

// Cloudflare's own answers when the tunnel is down (the computer running the stack is off or
// asleep): 502/503/504, or 530 when no connector is online.
const ORIGIN_DOWN = new Set([502, 503, 504, 530])

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (!PROXIED.some((prefix) => url.pathname.startsWith(prefix))) {
      return staticFallback(request, url, env)
    }
    if (!env.ORIGIN_URL || !env.ORIGIN_SECRET) {
      return offline('The data server is not connected yet.')
    }

    const headers = new Headers(request.headers)
    headers.set('X-Origin-Secret', env.ORIGIN_SECRET)
    headers.set('X-Visitor-IP', request.headers.get('CF-Connecting-IP') ?? '')

    let response
    try {
      response = await fetch(new URL(url.pathname + url.search, env.ORIGIN_URL), {
        method: request.method,
        headers,
        body: request.body,
        redirect: 'manual',
      })
    } catch {
      return offline()
    }
    const isJson = response.headers.get('Content-Type')?.includes('json')
    if (ORIGIN_DOWN.has(response.status) && !isJson) return offline()
    // Streams (the chat's server-sent events) pass through unbuffered: only headers change.
    return withHeaders(response, API_HEADERS)
  },
}

// Reached only for a path with no file (wrangler.jsonc: not_found_handling "none"); files
// that exist never run the Worker.
// - /assets/ holds only content-hashed build files, so a miss there is a file of an older
//   build, asked for by a tab opened before the last deploy. It gets a plain 404 that is never
//   cached, never index.html: a script request answered with HTML fails with a confusing
//   error, and could be cached under the script's name. The app then reloads once
//   (src/shell/chunkRecovery.ts).
// - Any other path is a client-side route: index.html, whose router shows the page, or its
//   noindex "not found". The assets layer adds public/_headers (security, no-cache).
async function staticFallback(request, url, env) {
  if (url.pathname.startsWith('/assets/')) {
    return new Response('Not found\n', {
      status: 404,
      headers: {
        'Content-Type': 'text/plain; charset=utf-8',
        'Cache-Control': 'no-store',
        ...API_HEADERS,
      },
    })
  }
  return env.ASSETS.fetch(new Request(new URL('/', url), request))
}

function offline(detail = 'The data server is offline right now. Please try again later.') {
  return Response.json(
    { detail },
    { status: 503, headers: { 'Retry-After': '300', ...API_HEADERS } },
  )
}
