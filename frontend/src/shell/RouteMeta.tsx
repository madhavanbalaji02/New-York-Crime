import { useEffect } from 'react'
import { useLocation } from 'react-router'
import { NOT_FOUND, SITE, canonicalUrl, routeFor } from '../seo/routes.mjs'

// Keeps the document's title, description, canonical URL and social tags in step with the
// route as the visitor moves around the app. The first load already has them in its HTML
// (scripts/prerender.mjs); this covers client-side navigation. Unknown paths are marked
// noindex. Query strings and fragments never reach the canonical URL.

function setMeta(attr: 'name' | 'property', key: string, value: string) {
  let el = document.head.querySelector<HTMLMetaElement>(`meta[${attr}="${key}"]`)
  if (!el) {
    el = document.createElement('meta')
    el.setAttribute(attr, key)
    document.head.appendChild(el)
  }
  el.content = value
}

function setCanonical(href: string | null) {
  let el = document.head.querySelector<HTMLLinkElement>('link[rel="canonical"]')
  if (!href) {
    el?.remove()
    return
  }
  if (!el) {
    el = document.createElement('link')
    el.rel = 'canonical'
    document.head.appendChild(el)
  }
  el.href = href
}

function applyRouteMeta(pathname: string) {
  const route = routeFor(pathname)
  const title = route?.title ?? NOT_FOUND.title
  const description = route?.description ?? NOT_FOUND.description
  document.title = title
  setMeta('name', 'description', description)
  setMeta('property', 'og:title', title)
  setMeta('property', 'og:description', description)
  setMeta('name', 'twitter:title', title)
  setMeta('name', 'twitter:description', description)
  const url = route ? canonicalUrl(route.path) : null
  setCanonical(url)
  if (url) setMeta('property', 'og:url', url)
  setMeta('property', 'og:image', SITE.url + SITE.image)
  const robots = document.head.querySelector('meta[name="robots"]')
  if (route) robots?.remove()
  else setMeta('name', 'robots', 'noindex')
}

export function RouteMeta() {
  const { pathname } = useLocation()
  useEffect(() => applyRouteMeta(pathname), [pathname])
  return null
}
